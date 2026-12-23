"""Queue-state transformations and durable event emission."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from .health import unavailable_gpu_ids
from .leases import prune_ended_leases
from .models import (
    ACTIVE_JOB_STATES,
    DEFAULT_PROJECT,
    TERMINAL_JOB_STATES,
    Assignment,
    NodeInventory,
    job_project,
)
from .protocol import EVENT_KINDS, artifact_publication
from .runtime import Controller
from .scheduler import available_resources
from .storage import (
    StorageError,
    activate_journal_generation,
    append_event,
    archive_terminal_job,
    create_journal_generation,
    latest_checkpoint,
    load_state,
    next_journal_generation,
    open_journal,
    prune_journal_generations,
    prune_report_receipts,
    queue_id,
    read_event_page,
    remove_cold_job_directories,
    remove_job_directories,
    sync_file,
    sync_report_inboxes,
    utc_now,
    write_state,
)

MAX_JOURNAL_BYTES = 64 * 1024 * 1024
# The snapshot holds every nonterminal job, terminal jobs still needed in hot
# state (pinned), and only this many recent terminal jobs for summaries.
MAX_TERMINAL_JOBS = 100
TERMINAL_COMPACTION_SLACK = 25
# Archiving writes two small files per job; a large backlog (for example when
# an old queue root is first adopted) drains over several ticks.
MAX_ARCHIVED_PER_TICK = 512
# Log directories outlive hot state for the most recently archived jobs that
# ran, independently of how many terminal jobs the snapshot retains.
MAX_RETAINED_LOG_JOBS = 1000


def _event_key(occurred_at: str, event_id: str) -> tuple[datetime, str]:
    return datetime.fromisoformat(occurred_at.replace("Z", "+00:00")), event_id


def _is_newer(
    event: dict[str, Any], workload: dict[str, Any], field: str
) -> bool:
    previous_at = workload.get(f"{field}_at")
    previous_id = workload.get(f"{field}_event_id")
    if not isinstance(previous_at, str) or not isinstance(previous_id, str):
        return True
    return _event_key(event["occurred_at"], event["event_id"]) >= _event_key(
        previous_at, previous_id
    )


def _remember_event(
    workload: dict[str, Any], field: str, event: dict[str, Any]
) -> None:
    workload[f"{field}_at"] = event["occurred_at"]
    workload[f"{field}_event_id"] = event["event_id"]


def _remember_armed_trigger_evidence(
    state: dict[str, Any], job: dict[str, Any], event: dict[str, Any]
) -> None:
    """Retain an armed trigger publication while replaying its journal event."""

    evacuation = state.get("evacuation")
    if not isinstance(evacuation, dict) or evacuation.get("state") != "armed":
        return
    request_id = evacuation.get("request_id")
    request = state.get("evacuation_requests", {}).get(request_id)
    trigger = request.get("trigger") if isinstance(request, dict) else None
    publication = artifact_publication(event.get("data"))
    if (
        not isinstance(request_id, str)
        or not isinstance(request, dict)
        or not isinstance(trigger, dict)
        or publication is None
        or job_project(job) != request.get("scope", {}).get("project_id")
        or job.get("workflow_id") != request.get("scope", {}).get("workflow_id")
        or job.get("task_id") != trigger.get("task_id")
        or publication.get("artifact_id") != trigger.get("artifact_id")
    ):
        return
    expected = job.get("launch_token")
    source = event.get("source")
    if not isinstance(source, dict) or (
        isinstance(expected, str) and source.get("launch_token") != expected
    ):
        return
    request["trigger_evidence"] = {
        "producer_job_id": job.get("id"),
        "producer_event_id": event.get("event_id"),
        "publication": copy.deepcopy(publication),
    }


def apply_workload_event(
    job: dict[str, Any], event: dict[str, Any], *, recorded_at: str
) -> None:
    """Project one validated producer event onto a job's current workload view.

    Producer reports cannot directly alter lifecycle or placement fields. A
    strictly typed artifact publication may separately satisfy an explicitly
    declared workflow condition in the controller; this projection itself only
    keeps the bounded latest values agents need for a quick status check.
    """

    data = copy.deepcopy(event["data"])
    workload = job.setdefault(
        "workload",
        {
            "phase": None,
            "status": None,
            "phase_at": None,
            "phase_event_id": None,
            "progress": None,
            "progress_at": None,
            "progress_event_id": None,
            "last_update_at": None,
            "last_update_event_id": None,
            "last_recorded_at": None,
            "last_milestone": None,
            "latest_artifacts": [],
            "last_notice": None,
        },
    )
    kind = event["kind"]
    if kind == "workload.phase" and _is_newer(event, workload, "phase"):
        workload["phase"] = data.get("phase")
        workload["status"] = data.get("status")
        _remember_event(workload, "phase", event)
    elif kind == "workload.progress":
        if _is_newer(event, workload, "progress"):
            workload["progress"] = data
            _remember_event(workload, "progress", event)
        if _is_newer(event, workload, "phase"):
            if isinstance(data.get("phase"), str):
                workload["phase"] = data["phase"]
            workload["status"] = "active"
            _remember_event(workload, "phase", event)
    elif kind == "workload.milestone" and _is_newer(
        event, workload, "milestone"
    ):
        workload["last_milestone"] = {
            **data,
            "occurred_at": event["occurred_at"],
            "event_id": event["event_id"],
        }
        _remember_event(workload, "milestone", event)
    elif kind == "workload.artifact":
        artifacts = [
            item
            for item in list(workload.get("latest_artifacts") or [])
            if item.get("event_id") != event["event_id"]
        ]
        artifacts.append(
            {
                **data,
                "occurred_at": event["occurred_at"],
                "event_id": event["event_id"],
                "source": copy.deepcopy(event.get("source", {})),
            }
        )
        artifacts.sort(
            key=lambda item: _event_key(item["occurred_at"], item["event_id"])
        )
        workload["latest_artifacts"] = artifacts[-8:]
        try:
            publication = artifact_publication(data)
        except ValueError:
            publication = None
        if publication is not None:
            evidence = [
                item
                for item in list(job.get("artifact_evidence") or [])
                if item.get("producer_event_id") != event["event_id"]
            ]
            evidence.append(
                {
                    "publication": publication,
                    "producer_event_id": event["event_id"],
                    "occurred_at": event["occurred_at"],
                    "source": copy.deepcopy(event.get("source", {})),
                }
            )
            evidence.sort(
                key=lambda item: _event_key(
                    item["occurred_at"], item["producer_event_id"]
                )
            )
            job["artifact_evidence"] = evidence[-8:]
    elif kind == "workload.notice" and _is_newer(event, workload, "notice"):
        workload["last_notice"] = {
            **data,
            "occurred_at": event["occurred_at"],
            "event_id": event["event_id"],
        }
        _remember_event(workload, "notice", event)
    if _is_newer(event, workload, "last_update"):
        workload["last_update_at"] = event["occurred_at"]
        workload["last_update_event_id"] = event["event_id"]
    workload["last_recorded_at"] = recorded_at


def job_lease_id(job: dict[str, Any]) -> str | None:
    """Return the lease a job's current or last assignment is on.

    ``None`` is the controller's own (primary) allocation.
    """

    for key in ("assignment", "last_assignment"):
        assignment = job.get(key)
        if isinstance(assignment, dict):
            lease_id = assignment.get("lease_id")
            return lease_id if isinstance(lease_id, str) else None
    lease_id = job.get("lease_id")
    return lease_id if isinstance(lease_id, str) else None


def all_active_assignments(state: dict[str, Any]) -> tuple[Assignment, ...]:
    """Decode every assignment on any allocation that still holds resources."""

    return tuple(
        Assignment.from_dict(job["assignment"])
        for job in state["jobs"].values()
        if job["state"] in ACTIVE_JOB_STATES and job.get("assignment") is not None
    )


def active_assignments(
    state: dict[str, Any], lease_id: str | None = None
) -> tuple[Assignment, ...]:
    """Decode the assignments still holding resources on one allocation.

    The default is the controller's primary allocation; pass a lease ID for a
    satellite allocation. Node names are only unique within one allocation.
    """

    return tuple(
        assignment
        for assignment in all_active_assignments(state)
        if assignment.lease_id == lease_id
    )


def refresh_nodes(
    state: dict[str, Any], inventory: tuple[NodeInventory, ...]
) -> None:
    """Rebuild the public per-node ledger from active assignments."""

    assignments = active_assignments(state)
    health = state.get("gpu_health")
    health_view = health if isinstance(health, dict) else {}
    unavailable = unavailable_gpu_ids(health_view, inventory)
    free_by_node = {
        item.name: item
        for item in available_resources(inventory, assignments, unavailable)
    }
    raw_health_nodes = health_view.get("nodes")
    health_nodes = raw_health_nodes if isinstance(raw_health_nodes, dict) else {}
    nodes = {
        item.name: {
            "capacity": item.to_dict(),
            "free": {
                "gpu_ids": list(free_by_node[item.name].gpu_ids),
                "cpus": free_by_node[item.name].cpus,
                "memory_gb": free_by_node[item.name].memory_gb,
            },
            "assignments": {},
            "unavailable_gpu_ids": sorted(unavailable.get(item.name, ())),
            "gpu_devices": _gpu_device_view(
                item, health_nodes.get(item.name)
            ),
        }
        for item in inventory
    }
    for assignment in assignments:
        for reservation in assignment.reservations:
            node = nodes[reservation.node]
            node["assignments"][assignment.job_id] = reservation.to_dict()
    raw_holds = health_view.get("holds")
    for hold in (raw_holds.values() if isinstance(raw_holds, dict) else ()):
        node = nodes.get(hold.get("node")) if isinstance(hold, dict) else None
        if node is None:
            continue
        for job_id, status in (hold.get("sentinels") or {}).items():
            if job_id in node["assignments"]:
                node.setdefault("gpu_holds", {})[job_id] = {
                    "uuid": hold.get("uuid"),
                    "state": status,
                }
    state["nodes"] = nodes
    state["updated_at"] = utc_now()


def _gpu_device_view(
    inventory: NodeInventory, node_health: object
) -> list[dict[str, Any]]:
    """Return one bounded public identity/status record per scheduler slot."""

    raw_devices = (
        node_health.get("devices") if isinstance(node_health, dict) else None
    )
    devices = raw_devices.values() if isinstance(raw_devices, dict) else ()
    by_slot = {
        device.get("slot"): device
        for device in devices
        if isinstance(device, dict) and type(device.get("slot")) is int
    }
    return [
        copy.deepcopy(
            by_slot.get(
                slot,
                {
                    "node": inventory.name,
                    "slot": slot,
                    "uuid": None,
                    "status": "unknown",
                    "last_sample_at": None,
                    "last_received_at": None,
                },
            )
        )
        for slot in inventory.gpu_ids
    ]


def emit(
    controller: Controller,
    kind: str,
    *,
    job: dict[str, Any] | None = None,
    job_id: str | None = None,
    data: dict[str, Any] | None = None,
    durable: bool = True,
    snapshot: bool = True,
    occurred_at: str | None = None,
    source_event_id: str | None = None,
    source: dict[str, str] | None = None,
    report_id: str | None = None,
    report_digest: str | None = None,
) -> dict[str, Any]:
    """Append one ordered event, then optionally publish the new snapshot.

    Lifecycle events carry a complete ``job`` image for recovery. High-rate
    output and workload events should pass only ``job_id`` and a small delta.
    """

    state = controller.state
    state["last_seq"] += 1
    recorded_at = utc_now()
    event: dict[str, Any] = {
        "v": 1,
        "queue_id": state["queue_id"],
        "seq": state["last_seq"],
        "event_id": f"{state['queue_id']}:{state['last_seq']}",
        "at": recorded_at,
        "recorded_at": recorded_at,
        "kind": kind,
        "allocation_id": controller.allocation_id,
    }
    if occurred_at is not None:
        event["occurred_at"] = occurred_at
    if source_event_id is not None:
        event["source_event_id"] = source_event_id
    if source is not None:
        event["source"] = dict(source)
    if report_id is not None:
        event["report_id"] = report_id
    if report_digest is not None:
        event["report_digest"] = report_digest
    if job is not None:
        if job_id is not None and job_id != job["id"]:
            raise ValueError("job and job_id refer to different jobs")
        job_id = str(job["id"])
    if job_id is not None:
        event["job_id"] = job_id
        authoritative = job or state.get("jobs", {}).get(job_id)
        if isinstance(authoritative, dict):
            event["project_id"] = job_project(authoritative)
    if job is not None:
        # Complete images let a missing or stale snapshot be rebuilt.
        event["job"] = copy.deepcopy(job)
    if data is not None:
        event["data"] = data
        if "job_id" in data and "job_id" not in event:
            event["job_id"] = data["job_id"]
    deferred = controller.commit_depth > 0
    append_event(controller.journal, event, sync=durable and not deferred)
    state["journal_offset"] = controller.journal.tell()
    if deferred:
        # Inside a group commit the enclosing block publishes one cumulative
        # snapshot after one journal sync. Nothing outside the controller can
        # observe this event before then, because readers stop at the
        # committed watermark.
        if durable or snapshot:
            controller.commit_pending = True
        return event
    if snapshot:
        refresh_nodes(state, controller.inventory)
        write_state(controller.root, state)
    if durable:
        _reopen_journal(controller)
    return event


def emit_submission(
    controller: Controller,
    submission_id: str,
    jobs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Commit a complete admission set in one recoverable journal record."""

    state = controller.state
    state["last_seq"] += 1
    recorded_at = utc_now()
    projects = {job_project(job) for job in jobs}
    event: dict[str, Any] = {
        "v": 1,
        "queue_id": state["queue_id"],
        "seq": state["last_seq"],
        "event_id": f"{state['queue_id']}:{state['last_seq']}",
        "at": recorded_at,
        "recorded_at": recorded_at,
        "kind": "submission.admitted",
        "allocation_id": controller.allocation_id,
        "submission_id": submission_id,
        "jobs": copy.deepcopy(jobs),
    }
    if len(projects) == 1:
        event["project_id"] = projects.pop()
    append_event(controller.journal, event, sync=True)
    state["journal_offset"] = controller.journal.tell()
    _reopen_journal(controller)
    return event


def _reopen_journal(controller: Controller) -> None:
    """Replace a committed append handle before a network filesystem ages it."""

    replacement = open_journal(
        controller.root, int(controller.state.get("journal_generation", 0))
    )
    controller.journal.close()
    controller.journal = replacement


def commit_snapshot(controller: Controller) -> None:
    """Durably commit prior events, then publish one cumulative state image.

    Actions registered with :func:`after_commit` run only after both the
    journal and the snapshot containing their effects are durable.
    """

    sync_file(controller.journal)
    refresh_nodes(controller.state, controller.inventory)
    write_state(controller.root, controller.state)
    _reopen_journal(controller)
    controller.commit_pending = False
    actions, controller.after_commit = controller.after_commit, []
    for action in actions:
        action()


@contextmanager
def group_commit(controller: Controller) -> Iterator[None]:
    """Apply a batch of transitions, then publish them with one commit.

    Inside the block :func:`emit` appends events without a journal sync or a
    snapshot replacement. When the outermost block exits normally, a single
    :func:`commit_snapshot` syncs the journal, replaces ``state.json`` once,
    and runs the deferred post-commit actions (for example removing the
    command files whose effects are now durable). Nested blocks join the
    outermost one. If the block raises, nothing is committed or acknowledged:
    a restarted controller replays whatever reached the journal and retries
    the unacknowledged inbox items.

    Code inside the block that performs an external side effect which must
    follow a durable transition (a signal, a launch) calls
    :func:`ensure_committed` first.
    """

    controller.commit_depth += 1
    try:
        yield
    except BaseException:
        controller.commit_depth -= 1
        if controller.commit_depth == 0:
            controller.after_commit.clear()
        raise
    controller.commit_depth -= 1
    if controller.commit_depth == 0 and (
        controller.commit_pending or controller.after_commit
    ):
        commit_snapshot(controller)


def ensure_committed(controller: Controller) -> None:
    """Make every transition emitted so far durable before a side effect."""

    if controller.commit_pending:
        commit_snapshot(controller)


def after_commit(controller: Controller, action: Callable[[], None]) -> None:
    """Run ``action`` once the transitions emitted so far are durable."""

    if controller.commit_depth == 0 and not controller.commit_pending:
        action()
    else:
        controller.after_commit.append(action)


def compact_journal(
    controller: Controller,
    *,
    max_bytes: int = MAX_JOURNAL_BYTES,
    max_terminal_jobs: int = MAX_TERMINAL_JOBS,
    terminal_slack: int = TERMINAL_COMPACTION_SLACK,
    max_archived: int = MAX_ARCHIVED_PER_TICK,
    max_retained_logs: int = MAX_RETAINED_LOG_JOBS,
    pinned: AbstractSet[str] = frozenset(),
) -> bool:
    """Archive old terminal jobs, and rotate the journal when it is too large.

    Archiving is an ordinary journaled transition (``jobs.archived``), so it
    neither rotates the journal nor resets observer cursors.
    """

    archived = archive_terminal_jobs(
        controller,
        max_terminal_jobs=max_terminal_jobs,
        terminal_slack=terminal_slack,
        limit=max_archived,
        max_retained_logs=max_retained_logs,
        pinned=pinned,
    )
    if max_bytes > 0 and controller.journal.tell() > max_bytes:
        rotate_journal(controller)
        return True
    return archived > 0


def archive_terminal_jobs(
    controller: Controller,
    *,
    max_terminal_jobs: int = MAX_TERMINAL_JOBS,
    terminal_slack: int = TERMINAL_COMPACTION_SLACK,
    limit: int = MAX_ARCHIVED_PER_TICK,
    max_retained_logs: int = MAX_RETAINED_LOG_JOBS,
    pinned: AbstractSet[str] = frozenset(),
) -> int:
    """Move the oldest unpinned terminal jobs into the per-job archive.

    Compact records are written first; the hot-state removal is then journaled
    as one ``jobs.archived`` record and becomes durable with the enclosing
    commit. A crash in between leaves the jobs hot, and re-archiving them later
    overwrites the same records. Returns the number of jobs archived.
    """

    if max_terminal_jobs < 0:
        return 0
    terminal = [
        job
        for job in controller.state["jobs"].values()
        if job.get("state") in TERMINAL_JOB_STATES and job.get("id") not in pinned
    ]
    if len(terminal) <= max_terminal_jobs + max(terminal_slack, 0):
        return 0
    terminal.sort(
        key=lambda job: (
            str(job.get("finished_at") or job.get("submitted_at") or ""),
            int(job.get("queue_order", 0)),
        )
    )
    archived: list[dict[str, Any]] = []
    for job in terminal[: max(0, min(len(terminal) - max_terminal_jobs, limit))]:
        try:
            archive_terminal_job(controller.root, job)
        except (OSError, StorageError) as exc:
            emit(
                controller,
                "notice",
                data={
                    "kind": "storage.item_skipped",
                    "operation": "archive_terminal_job",
                    "item": str(job.get("id", "unknown")),
                    "error": str(exc),
                },
                snapshot=False,
            )
            continue
        archived.append(job)
    if not archived:
        return 0
    # Log retention is one global FIFO of [job_id, project_id] pairs.
    retained = [list(entry) for entry in controller.state.get("retained_log_jobs") or []]
    added = [[str(job["id"]), job_project(job)] for job in archived if job.get("started_at")]
    overflow = max(0, len(retained) + len(added) - max(max_retained_logs, 0))
    released = (retained + added)[:overflow]
    # One record per project keeps job IDs inside their project's event scope.
    projects = sorted({job_project(job) for job in archived} | {entry[1] for entry in released})
    for project_id in projects:
        project_jobs = [job for job in archived if job_project(job) == project_id]
        counts: dict[str, int] = {}
        for job in project_jobs:
            state_name = str(job.get("state", "unknown"))
            counts[state_name] = counts.get(state_name, 0) + 1
        record = {
            "project_id": project_id,
            "job_ids": [str(job["id"]) for job in project_jobs],
            "counts": counts,
            "retained_logs": [entry[0] for entry in added if entry[1] == project_id],
            "released_logs": [entry[0] for entry in released if entry[1] == project_id],
        }
        apply_archive_record(controller.state, record)
        emit(controller, "jobs.archived", data=record)
    if released:
        released_ids = [entry[0] for entry in released]
        after_commit(
            controller, lambda: remove_job_directories(controller.root, released_ids)
        )
    return len(archived)


def apply_archive_record(state: dict[str, Any], record: dict[str, Any]) -> None:
    """Apply one project's ``jobs.archived`` transition to a state image."""

    project_id = record["project_id"]
    jobs = state.setdefault("jobs", {})
    for job_id in record.get("job_ids") or []:
        jobs.pop(job_id, None)
    archived_counts = state.setdefault("archived_counts", {})
    project_counts = state.setdefault("archived_project_counts", {}).setdefault(
        project_id, {}
    )
    for name, count in (record.get("counts") or {}).items():
        archived_counts[name] = int(archived_counts.get(name, 0)) + int(count)
        project_counts[name] = int(project_counts.get(name, 0)) + int(count)
    state["archived_jobs"] = sum(int(count) for count in archived_counts.values())
    released = set(record.get("released_logs") or [])
    state["retained_log_jobs"] = [
        entry
        for entry in [
            *(state.get("retained_log_jobs") or []),
            *([job_id, project_id] for job_id in record.get("retained_logs") or []),
        ]
        if entry[0] not in released
    ]


def apply_bulk_event(state: dict[str, Any], kind: str, data: dict[str, Any]) -> None:
    """Apply one journaled bulk-operation transition to a state image."""

    operations = state.setdefault("bulk_operations", {})
    request_id = data.get("request_id")
    if not isinstance(request_id, str):
        return
    if kind == "jobs.cancel_started" and isinstance(data.get("operation"), dict):
        operations[request_id] = copy.deepcopy(data["operation"])
    elif kind == "jobs.cancel_progress" and isinstance(operations.get(request_id), dict):
        operations[request_id]["position"] = data["position"]
        operations[request_id]["counts"] = copy.deepcopy(data["counts"])
    elif kind == "jobs.cancel_completed":
        operations.pop(request_id, None)


def log_directories_to_keep(state: dict[str, Any]) -> set[str]:
    """Return job IDs whose log directories must survive cleanup."""

    return {
        *state.get("jobs", {}),
        *(entry[0] for entry in state.get("retained_log_jobs") or []),
    }


def rotate_journal(controller: Controller) -> None:
    """Start a new journal generation from a checkpoint of the current state."""

    commit_snapshot(controller)
    current = int(controller.state.get("journal_generation", 0))
    generation = next_journal_generation(controller.root, current)
    checkpoint = copy.deepcopy(controller.state)
    checkpoint["journal_generation"] = generation
    checkpoint["journal_offset"] = 0
    create_journal_generation(controller.root, generation, checkpoint)

    old_journal = controller.journal
    controller.state["journal_generation"] = generation
    controller.state["journal_offset"] = 0
    write_state(controller.root, controller.state)
    activate_journal_generation(controller.root, generation)
    controller.journal = open_journal(controller.root, generation)
    old_journal.close()
    # Keep one prior generation briefly so a reader which raced the atomic
    # state replacement can finish; older cursors reset from the new snapshot.
    retained_generations = {current, generation}
    prune_journal_generations(controller.root, retained_generations)
    sync_report_inboxes(controller.root)
    prune_report_receipts(controller.root, retained_generations)
    remove_cold_job_directories(controller.root, log_directories_to_keep(controller.state))


def load_recovered_state(root: Path) -> dict[str, Any]:
    """Load a snapshot and replay newer complete job images from the journal."""

    state = load_state(root)
    rebuilding = state is None
    if rebuilding:
        recovered = latest_checkpoint(root)
        if recovered is not None:
            _, state = recovered
            rebuilding = False
        else:
            state = {
                "v": 1,
                "queue_id": queue_id(root),
                "last_seq": 0,
                "journal_generation": 0,
                "journal_offset": 0,
                "allocation": None,
                "nodes": {},
                "gpu_health": None,
                "jobs": {},
                "report_acks": {},
                "report_ack_v": 1,
                "next_queue_order": 0,
                "archived_jobs": 0,
                "archived_counts": {},
                "archived_project_counts": {},
                "draining": False,
                "drain_requested": False,
                "launches_paused": False,
                "evacuation": None,
                "evacuation_requests": {},
                "evacuation_history": {},
                "evacuation_cancel_requests": {},
                "bulk_operations": {},
                "retained_log_jobs": [],
                "leases": {},
                "lease_pools": {},
                "updated_at": utc_now(),
            }
    generation = int(state.get("journal_generation", 0))
    if not rebuilding and generation > 0:
        activate_journal_generation(root, generation)
    events, journal_offset, _ = read_event_page(
        root,
        after=int(state.get("last_seq", 0)),
        offset=0 if rebuilding else int(state.get("journal_offset", 0)),
        generation=generation,
    )
    for event in events:
        allocation_id = event.get("allocation_id")
        allocation_kind = event.get("kind") in {
            "allocation.started",
            "allocation.resumed",
        }
        if allocation_id and (state.get("allocation") is None or allocation_kind):
            recovered_allocation = {
                "id": str(allocation_id),
                "state": "recovered",
            }
            data = event.get("data")
            if allocation_kind and isinstance(data, dict):
                incarnation = data.get("incarnation")
                if isinstance(incarnation, dict):
                    recovered_allocation["incarnation"] = copy.deepcopy(incarnation)
                release = data.get("controller_release")
                recovered_allocation["controller_release"] = (
                    release.strip()
                    if isinstance(release, str) and release.strip()
                    else "unknown"
                )
            else:
                recovered_allocation["controller_release"] = "unknown"
            state["allocation"] = recovered_allocation
        admitted = event.get("jobs") if event.get("kind") == "submission.admitted" else None
        if isinstance(admitted, list):
            for candidate in admitted:
                if isinstance(candidate, dict) and "id" in candidate:
                    state.setdefault("jobs", {})[str(candidate["id"])] = candidate
        job = event.get("job")
        if isinstance(job, dict) and "id" in job:
            state.setdefault("jobs", {})[str(job["id"])] = job
        elif event.get("kind") in EVENT_KINDS:
            current = state.setdefault("jobs", {}).get(event.get("job_id"))
            if (
                isinstance(current, dict)
                and isinstance(event.get("source_event_id"), str)
                and isinstance(event.get("occurred_at"), str)
                and isinstance(event.get("data"), dict)
            ):
                apply_workload_event(
                    current,
                    {
                        "event_id": event["source_event_id"],
                        "occurred_at": event["occurred_at"],
                        "kind": event["kind"],
                        "source": event.get("source", {}),
                        "data": event["data"],
                    },
                    recorded_at=str(event.get("recorded_at") or event.get("at") or ""),
                )
                _remember_armed_trigger_evidence(
                    state,
                    current,
                    {
                        "event_id": event["source_event_id"],
                        "occurred_at": event["occurred_at"],
                        "kind": event["kind"],
                        "source": event.get("source", {}),
                        "data": event["data"],
                    },
                )
        if event.get("kind") == "jobs.archived" and isinstance(event.get("data"), dict):
            apply_archive_record(state, event["data"])
        if event.get("kind") in {
            "jobs.cancel_started",
            "jobs.cancel_progress",
            "jobs.cancel_completed",
        } and isinstance(event.get("data"), dict):
            apply_bulk_event(state, event["kind"], event["data"])
        if event.get("kind", "").startswith("lease."):
            apply_lease_event(state, event)
        if event.get("kind") == "resource.gpu_health_changed":
            data = event.get("data")
            recovered_health = data.get("gpu_health") if isinstance(data, dict) else None
            if isinstance(recovered_health, dict):
                state["gpu_health"] = copy.deepcopy(recovered_health)
        report_id = event.get("report_id")
        if isinstance(report_id, str):
            digest = event.get("report_digest")
            state.setdefault("report_acks", {})[report_id] = (
                digest if isinstance(digest, str) else None
            )
        if event.get("kind") == "allocation.started":
            state["draining"] = False
            state["drain_requested"] = False
            state["launches_paused"] = False
        elif event.get("kind") == "allocation.draining":
            state["draining"] = True
            state["drain_requested"] = True
            if isinstance(state.get("allocation"), dict):
                state["allocation"]["state"] = "draining"
        elif event.get("kind") == "allocation.placement_changed":
            allocation = state.get("allocation") or {}
            data = event.get("data") or {}
            if data.get("id") == allocation.get("id"):
                allocation["placement_draining"] = data["draining"]
        elif event.get("kind") == "allocation.launches_paused":
            state["launches_paused"] = True
        elif event.get("kind") == "allocation.launches_resumed":
            state["draining"] = False
            state["drain_requested"] = False
            state["launches_paused"] = False
            if isinstance(state.get("allocation"), dict):
                state["allocation"]["state"] = "running"
        if event.get("kind", "").startswith("evacuation."):
            data = event.get("data")
            if isinstance(data, dict):
                evacuation = data.get("evacuation")
                request_id = data.get("request_id")
                request = data.get("request")
                if isinstance(evacuation, dict):
                    evacuation_id = evacuation.get("request_id")
                    if isinstance(evacuation_id, str):
                        state.setdefault("evacuation_history", {})[
                            evacuation_id
                        ] = copy.deepcopy(evacuation)
                        # Cancellation events correlate by their separate
                        # command ID, while the operation remains keyed by
                        # its original evacuation ID.
                        if event.get("kind") in {
                            "evacuation.cancelled",
                            "evacuation.cancel_replayed",
                        }:
                            operation_id = data.get("evacuation_request_id")
                            if operation_id != evacuation_id:
                                operation_id = evacuation_id
                            current = state.get("evacuation")
                            if (
                                not isinstance(current, dict)
                                or current.get("request_id") == operation_id
                            ):
                                state["evacuation"] = copy.deepcopy(evacuation)
                            if isinstance(request, dict):
                                state.setdefault("evacuation_requests", {})[
                                    operation_id
                                ] = copy.deepcopy(request)
                            cancel_request_id = data.get("cancel_request_id", request_id)
                            cancel_request = data.get("cancel_request")
                            if (
                                isinstance(cancel_request_id, str)
                                and isinstance(cancel_request, dict)
                            ):
                                state.setdefault("evacuation_cancel_requests", {})[
                                    cancel_request_id
                                ] = copy.deepcopy(cancel_request)
                            if (
                                data.get("cleared_drain") is True
                                and (
                                    not isinstance(current, dict)
                                    or current.get("request_id") == operation_id
                                )
                            ):
                                state["draining"] = False
                                state["drain_requested"] = False
                                if isinstance(state.get("allocation"), dict):
                                    state["allocation"]["state"] = "running"
                        else:
                            state["evacuation"] = copy.deepcopy(evacuation)
                            if isinstance(request_id, str) and isinstance(request, dict):
                                state.setdefault("evacuation_requests", {})[request_id] = copy.deepcopy(
                                    request
                                )
                            if event.get("kind") == "evacuation.requested" and evacuation.get("source_hold") is None:
                                state["draining"] = True
                                state["drain_requested"] = True
                                if isinstance(state.get("allocation"), dict):
                                    state["allocation"]["state"] = "draining"
                            elif (
                                event.get("kind") == "evacuation.complete"
                                and evacuation.get("resume_after") is True
                            ):
                                state["draining"] = False
                                state["drain_requested"] = False
                                if isinstance(state.get("allocation"), dict):
                                    state["allocation"]["state"] = "running"
        state["last_seq"] = max(int(state.get("last_seq", 0)), int(event["seq"]))
    state["journal_offset"] = journal_offset
    state.setdefault("report_acks", {})
    state["next_queue_order"] = max(
        int(state.get("next_queue_order", 0)),
        max(
            (int(job.get("queue_order", 0)) for job in state["jobs"].values()),
            default=0,
        ),
    )
    state.setdefault("archived_jobs", 0)
    state.setdefault("archived_counts", {})
    if "archived_project_counts" not in state:
        # Every archive created before projects existed belongs to default.
        state["archived_project_counts"] = {
            DEFAULT_PROJECT: copy.deepcopy(state["archived_counts"])
        }
    state.setdefault("drain_requested", False)
    state.setdefault("launches_paused", False)
    state.setdefault("evacuation", None)
    state.setdefault("evacuation_requests", {})
    state.setdefault("evacuation_history", {})
    state.setdefault("evacuation_cancel_requests", {})
    state.setdefault("bulk_operations", {})
    state.setdefault("retained_log_jobs", [])
    state.setdefault("leases", {})
    state.setdefault("lease_pools", {})
    return state


def apply_pool_command(state: dict[str, Any], record: dict[str, Any]) -> None:
    """Record pool settings changed by a command, for clients and for a restart."""

    state["lease_pool_command"] = copy.deepcopy(record)
    allocation = state.get("allocation")
    if not isinstance(allocation, dict):
        return
    if record["current"] is None:
        allocation.pop("lease_settings", None)
    else:
        allocation["lease_settings"] = copy.deepcopy(record["current"])


def apply_lease_event(state: dict[str, Any], event: dict[str, Any]) -> None:
    """Replay one lease transition from its complete lease or pool image."""

    data = event.get("data")
    if not isinstance(data, dict):
        return
    if event.get("kind") == "lease.autoscale":
        state["lease_autoscale"] = copy.deepcopy(data.get("autoscale"))
    if event.get("kind") == "lease.pools_changed":
        apply_pool_command(state, data["lease_pool_command"])
    lease = data.get("lease")
    if isinstance(lease, dict) and isinstance(lease.get("lease_id"), str):
        leases = state.setdefault("leases", {})
        leases[lease["lease_id"]] = copy.deepcopy(lease)
        if lease.get("state") == "ended":
            prune_ended_leases(leases)
    pool = data.get("pool_status")
    name = data.get("pool")
    if isinstance(pool, dict) and isinstance(name, str):
        state.setdefault("lease_pools", {})[name] = copy.deepcopy(pool)
