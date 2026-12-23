"""The single-writer event loop for one Scruffy queue."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import time
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ._compat import UTC
from .bulk import cancel_selector, selector_matches, selector_summary
from .gpu_holds import advance_gpu_holds, arm_gpu_hold, hold_enforced, release_gpu_hold
from .health import (
    GPU_ISOLATION_MODES,
    HEALTH_MODES,
    HealthError,
    bind_health_incarnation,
    ensure_health_state,
    ingest_health_sample,
    reprobe_quarantine,
    set_quarantine,
)
from .health_worker import health_worker_release_sha256 as _health_worker_release_sha256
from .held_capacity import check_idle_holds
from .hold_swap import active_source_hold, plan_retry_placements, swap_plan
from .lease_runtime import (
    advance_releases,
    attach_lease,
    change_hold_drain,
    change_pools,
    find_lease,
    lease_command_outcome,
    observe_leases,
    plan_and_apply_leases,
    release_idle_on_shutdown,
    release_lease,
    report_autoscale,
    set_hold_drain,
    write_lease_heartbeat,
)
from .leases import (
    LeaseSettings,
    find_hold,
    is_live,
    lease_accepts,
    lease_inventory,
    lease_placement_reason,
    parse_time,
    pool_accepts,
    restored_lease_settings,
)
from .lifecycle import (
    begin_shutdown,
    drain_messages,
    poll_processes,
    record_terminal_result,
    remaining_time_limit,
    request_cancellation,
    schedule,
)
from .models import (
    ACTIVE_JOB_STATES,
    DEFAULT_PROJECT,
    TERMINAL_JOB_STATES,
    Assignment,
    NodeInventory,
    ResourceRequest,
    is_system_job,
    job_priority,
    job_project,
    node_name_key,
    normalize_project_id,
    validate_inventory,
)
from .protocol import artifact_publication, validate_event
from .provenance import read_result_record, write_request_record, write_result_record
from .runtime import (
    Controller,
    OutputNotifier,
    RunningProcess,
    abandon_processes,
    signal_process,
    stop_launcher,
)
from .scheduler import InvariantError, assert_invariants, request_can_ever_fit
from .slurm import (
    AllocationIncarnation,
    SlurmStep,
    allocation_metadata,
    build_health_srun_argv,
    build_srun_environment,
    cancel_step,
    lease_job,
    live_steps,
    signal_step,
)
from .slurm_runtime import step_snapshot
from .state import (
    after_commit,
    apply_workload_event,
    commit_snapshot,
    compact_journal,
    emit,
    emit_submission,
    ensure_committed,
    group_commit,
    job_lease_id,
    load_recovered_state,
    log_directories_to_keep,
)
from .storage import (
    StorageError,
    TransientStorageError,
    UnsafeRecovery,
    accept_known_requests,
    accept_reports,
    accept_request,
    accept_submission,
    acknowledge_commands,
    archive_terminal_job,
    command_sources,
    compact_report_receipts,
    controller_lock,
    create_immutable_json,
    create_job_id,
    ensure_layout,
    find_archived_job,
    job_identity_digest,
    list_archived_workflow,
    list_commands,
    list_reports,
    list_requests,
    list_submissions,
    open_journal,
    read_events,
    read_immutable_json,
    read_json,
    record_command_receipt,
    record_request_receipt,
    recovery_request_id,
    reject_request,
    remove_cold_job_directories,
    remove_command,
    remove_stale_state_temporaries,
    report_identity_digest,
    report_inbox_pending,
    report_streams,
    report_was_accepted,
    request_pending,
    request_receipt_digest,
    submission_identity_digest,
    utc_now,
)
from .submissions import job_from_spec
from .workflows import (
    AUTO_RECOVERY_REASONS,
    WorkflowError,
    artifact_conditions,
    mark_retry_exhaustion,
    resolve_blocked_jobs,
    resolve_dependencies,
    select_task_attempts,
    validate_workflows,
)

MAX_REPORTS_PER_TICK = 128
# Commands are applied in one group commit per tick. The bound keeps one tick
# short when thousands of command files are pending on a shared filesystem.
MAX_COMMANDS_PER_TICK = 512
# Each cancelled job writes an immutable result record, so a bulk operation
# over thousands of jobs advances over several ticks, one commit per tick.
MAX_BULK_CANCELS_PER_TICK = 512
MAX_REPORTED_UNKNOWN_JOB_IDS = 20
# Skips write immutable result records; a backlog drains over several ticks.
MAX_DEPENDENCY_SKIPS_PER_TICK = 512
# A producer's publication may be spooled just before it exits and become
# visible to the controller later on a shared filesystem. Its artifact
# waiters are skipped only after this settling time and an empty inbox.
ARTIFACT_SKIP_GRACE_SECONDS = 600
# How long after an upstream task finishes an inherit_slot dependent may claim
# the nodes it freed ahead of other queued work.
SLOT_HANDOFF_SECONDS = 60
REPORT_INBOX_RECHECK_SECONDS = 5
STORAGE_RETRY_SECONDS = 5
COMMAND_OUTCOME_KINDS = {
    "jobs.cancel_completed",
    "job.cancelled",
    "job.cancelling",
    "job.cancel_ignored",
    "command.rejected",
    "allocation.draining",
    "allocation.drain_ignored",
    "allocation.launches_resumed",
    "allocation.placement_changed",
    "allocation.resume_ignored",
    "resource.gpu_health_changed",
    "evacuation.requested",
    "evacuation.replayed",
    "evacuation.complete",
    "evacuation.partial",
    "evacuation.cancelled",
    "evacuation.cancel_replayed",
    "lease.attached",
    "lease.attach_ignored",
    "lease.releasing",
    "lease.release_ignored",
    "lease.placement_changed",
    "lease.pools_changed",
    "evacuation.awaiting_hold",
}

EVACUATION_TERMINAL_OUTCOMES = frozenset(
    {"completed", "retry_queued", "not_restartable", "timed_out", "lost"}
)


def _initialize_controller(
    *,
    root: Path,
    inventory: tuple[NodeInventory, ...],
    launcher: str,
    allocation_id: str,
    slurm_job_id: str | None,
    controller_release: str | None = None,
    poll_interval: float,
    cancel_grace: float,
    allocation_incarnation: AllocationIncarnation | None = None,
    start_paused: bool = False,
    drain_before_end_seconds: float = 900,
    evacuate_before_end_seconds: float = 0,
    gpu_health_mode: str = "observe",
    gpu_isolation: str = "gpu",
    gpu_health_interval: float = 10,
    legacy_report_projects: tuple[str, ...] = (),
    lease_settings: LeaseSettings | None = None,
) -> Controller:
    controller_release = _normalize_controller_release(controller_release)
    legacy_report_projects = tuple(normalize_project_id(p) for p in legacy_report_projects)
    # Only the lock-holding controller writes snapshots, so any temporary
    # replacement left by an interrupted predecessor is garbage.
    removed_temporaries = remove_stale_state_temporaries(root)
    state = load_recovered_state(root)
    health = ensure_health_state(state, mode=gpu_health_mode, isolation=gpu_isolation)
    worker_release = _health_worker_release_sha256()
    bind_health_incarnation(
        health,
        (allocation_incarnation.fingerprint_sha256 if allocation_incarnation is not None else None),
    )
    all_active = [
        job for job in state.get("jobs", {}).values() if job["state"] in ACTIVE_JOB_STATES
    ]
    # Satellite (lease) jobs survive any change of the primary allocation;
    # they are recovered against their own lease below.
    active = [job for job in all_active if job_lease_id(job) is None]
    lease_active = [job for job in all_active if job_lease_id(job) is not None]
    previous = state.get("allocation") or {}
    hub = launcher == "slurm" and not slurm_job_id
    if hub:
        if inventory or allocation_incarnation is not None:
            raise ValueError("a hub controller has no primary allocation inventory")
    elif launcher == "slurm" and (
        allocation_incarnation is None or allocation_incarnation.slurm_job_id != slurm_job_id
    ):
        raise ValueError("Slurm allocation incarnation is missing or differs")
    if lease_active and launcher != "slurm":
        raise UnsafeRecovery("lease jobs require the Slurm launcher; refusing unsafe recovery")
    previous_incarnation = None
    raw_previous_incarnation = previous.get("incarnation")
    if raw_previous_incarnation is not None:
        try:
            previous_incarnation = AllocationIncarnation.from_dict(raw_previous_incarnation)
        except (TypeError, ValueError) as exc:
            raise UnsafeRecovery(f"invalid persisted allocation incarnation: {exc}") from exc
        if previous.get("id") != previous_incarnation.slurm_job_id:
            raise UnsafeRecovery("persisted allocation ID differs from its incarnation")
    same_slurm_allocation = (
        launcher == "slurm"
        and previous.get("id") == allocation_id
        and previous_incarnation == allocation_incarnation
    )
    legacy_slurm_allocation = (
        launcher == "slurm"
        and not hub
        and raw_previous_incarnation is None
        and (
            previous.get("id") == allocation_id
            or (previous.get("id") is None and bool(state.get("jobs")))
        )
    )
    previous_allocation_id = previous.get("id")
    replacement = (
        launcher == "slurm"
        and isinstance(previous_allocation_id, str)
        and not same_slurm_allocation
    )
    if active and launcher == "local":
        raise UnsafeRecovery(
            "unresolved active jobs could still be running; refusing unsafe recovery"
        )
    if same_slurm_allocation:
        try:
            assignments = tuple(Assignment.from_dict(job["assignment"]) for job in active)
            assert_invariants(inventory, assignments)
        except (KeyError, ValueError, InvariantError) as exc:
            raise UnsafeRecovery(
                f"invalid active Slurm assignments; refusing recovery: {exc}"
            ) from exc
        if active and any(not job.get("launch_token") for job in active):
            raise UnsafeRecovery("active Slurm job has no launch token; refusing unsafe recovery")
        incarnation_sha256 = (
            allocation_incarnation.fingerprint_sha256
            if allocation_incarnation is not None
            else None
        )
        if active and any(
            job.get("allocation_incarnation_sha256") != incarnation_sha256 for job in active
        ):
            raise UnsafeRecovery(
                "active Slurm job allocation incarnation differs; refusing unsafe recovery"
            )
    live_lease_jobs, ended_lease_jobs = _partition_lease_jobs(state, lease_active)
    startup_lease_settings = lease_settings
    if launcher == "slurm":
        lease_settings, from_command = restored_lease_settings(
            state.get("lease_pool_command"), startup_lease_settings
        )
        if not from_command:
            state.pop("lease_pool_command", None)

    journal = open_journal(root, int(state.get("journal_generation", 0)))
    messages: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
    controller = Controller(
        root=root,
        inventory=inventory,
        launcher=launcher,
        allocation_id=allocation_id,
        slurm_job_id=slurm_job_id,
        allocation_incarnation=allocation_incarnation,
        poll_interval=poll_interval,
        cancel_grace=cancel_grace,
        drain_before_end_seconds=drain_before_end_seconds,
        evacuate_before_end_seconds=evacuate_before_end_seconds,
        state=state,
        journal=journal,
        messages=messages,
        output=OutputNotifier(messages),
        gpu_health_mode=gpu_health_mode,
        gpu_isolation=gpu_isolation,
        legacy_report_projects=legacy_report_projects,
        gpu_health_interval=gpu_health_interval,
        lease_settings=lease_settings,
        startup_lease_settings=startup_lease_settings,
        health_worker_release_sha256=worker_release,
        health_step_name=(
            f"scruffy-health-{allocation_incarnation.fingerprint_sha256[:12]}-{worker_release[:12]}"
            if launcher == "slurm"
            and gpu_health_mode != "off"
            and allocation_incarnation is not None
            else None
        ),
    )

    # Recovery is pure state: one group commit publishes every loss, retry
    # admission, and the allocation record with one snapshot write, which
    # matters when a large legacy snapshot is adopted.
    with group_commit(controller):
        if replacement:
            evacuation = state.get("evacuation")
            request = (
                state.get("evacuation_requests", {}).get(evacuation.get("request_id"))
                if isinstance(evacuation, dict)
                else None
            )
            if (
                isinstance(evacuation, dict)
                and evacuation.get("source_lease_id") is None
                and evacuation.get("state") not in {"complete", "partial", "cancelled"}
                and isinstance(request, dict)
            ):
                for target in evacuation.get("targets", {}).values():
                    if isinstance(target, dict) and target.get("outcome") not in EVACUATION_TERMINAL_OUTCOMES:
                        target.update({"outcome": "lost", "reason": "allocation_replaced"})
                evacuation["state"] = "partial"
                _evacuation_emit(controller, evacuation, request, "evacuation.partial")

        _reattach_slurm_jobs(controller, live_lease_jobs)
        if ended_lease_jobs:
            _lose_jobs(controller, ended_lease_jobs, "lease_ended")
            _recover_lost_workflow_jobs(controller)
        lost_reason = None
        if same_slurm_allocation:
            _reattach_slurm_jobs(controller, active)
        else:
            if legacy_slurm_allocation:
                active_lost_reason = "allocation_incarnation_unavailable"
            elif previous.get("id") == allocation_id:
                active_lost_reason = "allocation_incarnation_changed"
            else:
                active_lost_reason = "allocation_replaced"
            # A replaced or restarted Slurm incarnation cannot retain its old
            # steps. Legacy active records are not upgraded to a new incarnation;
            # launches remain paused below until an operator audits the old work.
            if _lose_jobs(controller, active, active_lost_reason):
                lost_reason = active_lost_reason
            if launcher == "slurm" and active_lost_reason in AUTO_RECOVERY_REASONS:
                _recover_lost_workflow_jobs(controller)

        # Queued and later workflow jobs have already crossed their dependency
        # gate. Persist the marker for snapshots created before the field existed.
        for job in state["jobs"].values():
            if isinstance(job.get("workflow_id"), str):
                job.setdefault("dependency_gate_passed", job.get("state") != "blocked")

        now = utc_now()
        metadata = allocation_metadata(allocation_id, launcher)
        metadata["controller_release"] = controller_release
        metadata["legacy_report_projects"] = list(legacy_report_projects)
        if allocation_incarnation is not None:
            metadata["incarnation"] = allocation_incarnation.to_dict()
        metadata.update(
            {
                "state": "running",
                "started_at": (previous.get("started_at", now) if same_slurm_allocation else now),
                "controller_started_at": now,
                "heartbeat_at": now,
            }
        )
        if slurm_job_id:
            metadata["slurm_job_id"] = slurm_job_id
        if hub:
            # The hub's own job deadline (if any) is not a capacity deadline.
            for key in ("deadline", "deadline_at"):
                metadata.pop(key, None)
            # A hub may run inside a small Slurm job of its own; that job is
            # not capacity, only the controller's lifetime.
            metadata["mode"] = "hub"
            metadata["controller_slurm_job_id"] = metadata.pop("slurm_job_id", None)
        if same_slurm_allocation and isinstance(previous.get("handover"), dict):
            metadata["handover"] = previous["handover"]
        if same_slurm_allocation and previous.get("placement_draining"):
            metadata["placement_draining"] = True
        metadata["drain_before_end_seconds"] = drain_before_end_seconds
        if lease_settings is not None:
            metadata["lease_settings"] = lease_settings.to_dict()
        deadline_at = metadata.get("deadline_at")
        if drain_before_end_seconds and isinstance(deadline_at, str):
            deadline = datetime.fromisoformat(deadline_at)
            metadata["automatic_drain_at"] = (
                (deadline - timedelta(seconds=drain_before_end_seconds))
                .astimezone(UTC)
                .isoformat(timespec="seconds")
            )
        if evacuate_before_end_seconds and isinstance(deadline_at, str):
            deadline = datetime.fromisoformat(deadline_at)
            metadata["automatic_evacuate_at"] = (
                (deadline - timedelta(seconds=evacuate_before_end_seconds))
                .astimezone(UTC)
                .isoformat(timespec="seconds")
            )
        drain_requested = bool(
            state.get(
                "drain_requested",
                state.get("draining") and previous.get("state") == "draining",
            )
        )
        # A drain belongs to one physical allocation incarnation. Slurm can reuse
        # the same job ID after requeue, but none of the old steps survive it.
        preserve_drain = drain_requested and (
            same_slurm_allocation or (launcher == "local" and previous.get("id") == allocation_id)
        )
        if preserve_drain:
            metadata["state"] = "draining"
        state["allocation"] = metadata
        state["draining"] = preserve_drain
        state["drain_requested"] = preserve_drain
        # Recovery owns existing steps but never admits additional work implicitly.
        # An operator must explicitly resume after checking the recovered snapshot.
        state["launches_paused"] = same_slurm_allocation or legacy_slurm_allocation or start_paused
        ineligible = [
            job["id"]
            for job in state["jobs"].values()
            if job["state"] in {"queued", "blocked"}
            and not _capacity_can_ever_fit(
                controller, ResourceRequest.from_dict(job["request"]), job_project(job)
            )
        ]
        if replacement:
            metadata["handover"] = {
                "previous_allocation_id": previous_allocation_id,
                "lost_jobs": len(active),
                "queued_jobs": sum(job["state"] == "queued" for job in state["jobs"].values()),
                "blocked_jobs": sum(job["state"] == "blocked" for job in state["jobs"].values()),
                "ineligible_jobs": len(ineligible),
            }
            if previous_incarnation is not None:
                metadata["handover"]["previous_incarnation_sha256"] = (
                    previous_incarnation.fingerprint_sha256
                )
        emit(
            controller,
            "allocation.resumed" if same_slurm_allocation else "allocation.started",
            data={
                "nodes": [item.to_dict() for item in inventory],
                "incarnation": (
                    allocation_incarnation.to_dict() if allocation_incarnation is not None else None
                ),
                "controller_release": controller_release,
                "reattached_jobs": (
                    [job["id"] for job in active] if same_slurm_allocation else []
                )
                + [job["id"] for job in live_lease_jobs],
                "lost_jobs": ([job["id"] for job in active] if lost_reason is not None else []),
                "lost_reason": lost_reason,
                "removed_stale_temporaries": removed_temporaries,
                **({"handover": metadata["handover"]} if replacement else {}),
            },
        )
        if state["launches_paused"]:
            emit(
                controller,
                "allocation.launches_paused",
                data={
                    "reason": (
                        "controller_restart"
                        if same_slurm_allocation
                        else (
                            "legacy_incarnation_audit_required"
                            if legacy_slurm_allocation
                            else "operator_requested"
                        )
                    )
                },
            )
        report_autoscale(controller)
    return controller


def _normalize_controller_release(value: str | None) -> str:
    """Resolve one explicit controller attestation without guessing a commit."""

    if value is None:
        value = os.environ.get("SCRUFFY_CONTROLLER_COMMIT")
        if value is None:
            return "unknown"
    if not isinstance(value, str) or not value.strip():
        raise ValueError("controller release must be a non-empty string")
    return value.strip()


def _lose_jobs(
    controller: Controller, jobs: list[dict[str, Any]], reason: str
) -> list[dict[str, Any]]:
    """Resolve active jobs whose allocation is gone; return the lost ones.

    A persisted loss result is the first half of the loss transaction, not a
    completed workflow outcome. Replay must retain its immutable
    timestamp/assignment while still emitting job.lost and admitting the
    deterministic successor. Any other persisted terminal result wins.
    """

    lost: list[dict[str, Any]] = []
    recovered_terminal: list[dict[str, Any]] = []
    for job in jobs:
        prior = read_result_record(controller.root, str(job["id"]))
        if (
            prior is not None
            and prior.get("state") in TERMINAL_JOB_STATES
            and prior.get("state") != "lost"
            and type(job.get("attempt")) is int
        ):
            job.update(
                {
                    "state": prior["state"],
                    "finished_at": prior.get("finished_at"),
                    "exit_code": prior.get("exit_code"),
                    "signal": prior.get("signal"),
                    "reason": prior.get("reason"),
                    "error": prior.get("error"),
                    "last_assignment": prior.get("assignment"),
                    "assignment": None,
                }
            )
            recovered_terminal.append(job)
            continue
        lost.append(job)
        job["state"] = "lost"
        job["finished_at"] = (
            (prior.get("finished_at") if prior is not None else None)
            or job.get("finished_at")
            or job.get("started_at")
            or job.get("submitted_at")
            or utc_now()
        )
        job["reason"] = reason
        _mark_retry_exhaustion(job, reason)
        job["last_assignment"] = (
            prior.get("assignment") if prior is not None else job.get("assignment")
        )
        job["assignment"] = None
        write_result_record(controller.root, job)
    for job in lost:
        emit(controller, "job.lost", job=job, snapshot=False)
    for job in recovered_terminal:
        emit(controller, f"job.{job['state']}", job=job, snapshot=False)
    return lost


def _partition_lease_jobs(
    state: dict[str, Any], jobs: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split active lease jobs into reattachable and provably ended ones.

    A lease record reaches ``ended`` only after Slurm confirmed its allocation
    gone, so none of its steps can still run. Jobs on a live lease are
    reattached exactly like primary jobs; inconsistent records refuse recovery.
    """

    leases = state.get("leases", {})
    live: list[dict[str, Any]] = []
    ended: list[dict[str, Any]] = []
    by_lease: dict[str, list[dict[str, Any]]] = {}
    for job in jobs:
        lease_id = job_lease_id(job)
        lease = leases.get(lease_id) if lease_id is not None else None
        if not isinstance(lease, dict) or lease.get("state") not in {"running", "releasing"}:
            ended.append(job)
            continue
        if not job.get("launch_token"):
            raise UnsafeRecovery("active lease job has no launch token; refusing unsafe recovery")
        try:
            incarnation = AllocationIncarnation.from_dict(lease.get("incarnation"))
        except (TypeError, ValueError) as exc:
            raise UnsafeRecovery(f"lease {lease_id} has an invalid incarnation: {exc}") from exc
        if job.get("allocation_incarnation_sha256") != incarnation.fingerprint_sha256:
            raise UnsafeRecovery(
                "active lease job allocation incarnation differs; refusing unsafe recovery"
            )
        by_lease.setdefault(str(lease_id), []).append(job)
        live.append(job)
    for lease_id, lease_jobs in by_lease.items():
        try:
            assert_invariants(
                lease_inventory(leases[lease_id]),
                tuple(Assignment.from_dict(job["assignment"]) for job in lease_jobs),
            )
        except (KeyError, ValueError, InvariantError) as exc:
            raise UnsafeRecovery(
                f"invalid active assignments on lease {lease_id}; refusing recovery: {exc}"
            ) from exc
    return live, ended


def _capacity_can_ever_fit(
    controller: Controller, request: ResourceRequest, project_id: str
) -> bool:
    """Return whether any capacity this controller can use could run a job.

    That is the primary allocation, a configured lease pool, or a live lease.
    A hub accepts everything: its capacity is open-ended because allocations
    can be attached later, so work waits rather than being rejected.
    """

    if controller.inventory and request_can_ever_fit(controller.inventory, request):
        return True
    settings = controller.lease_settings
    if settings is not None and any(
        pool_accepts(pool, request, project_id) for pool in settings.pools
    ):
        return True
    now = time.time()
    for lease in controller.state.get("leases", {}).values():
        if lease.get("kind") == "elastic":
            if lease_accepts(
                lease,
                request,
                project_id,
                now,
                settings=settings,
                untimed_margin_seconds=controller.drain_before_end_seconds,
            ):
                return True
        elif is_live(lease):
            inventory = lease_inventory(lease)
            if inventory and request_can_ever_fit(inventory, request):
                return True
    return controller.hub


def _unknown_constraint_nodes(controller: Controller, request: ResourceRequest) -> list[str]:
    """Return node names a request constrains that this controller cannot see.

    Allowed and excluded nodes must name the primary allocation or a live
    lease, so a typo is rejected instead of silently never matching. A hub's
    capacity is open-ended, and with lease pools a future elastic lease may
    land on a node not seen yet, so excluding such a node is accepted.
    """

    if controller.hub or not request.has_node_constraints:
        return []
    known = {node_name_key(node.name) for node in controller.inventory}
    for lease in controller.state.get("leases", {}).values():
        if is_live(lease):
            known.update(node_name_key(node.name) for node in lease_inventory(lease))
    names = list(request.allowed_nodes or ())
    settings = controller.lease_settings
    if settings is None or not settings.pools:
        names.extend(request.exclude_nodes or ())
    return sorted(name for name in names if node_name_key(name) not in known)


def _request_fit_error(
    controller: Controller, request: ResourceRequest, project_id: str
) -> tuple[str, str] | None:
    """Return ``(reason, error)`` when a request can never be admitted."""

    unknown = _unknown_constraint_nodes(controller, request)
    if unknown:
        return "unknown_nodes", f"request names nodes outside this allocation: {unknown!r}"
    if not _capacity_can_ever_fit(controller, request, project_id):
        return (
            "request_cannot_fit",
            "request cannot fit this allocation inventory or any lease pool",
        )
    return None


def _reattach_slurm_jobs(controller: Controller, jobs: list[dict[str, Any]]) -> None:
    """Restore ownership of persisted steps without their old local clients."""

    for job in jobs:
        job.pop("pid", None)
        running = RunningProcess(None, str(job["launch_token"]))
        running.closed_streams.update({"stdout", "stderr"})
        for stream_name in ("stdout", "stderr"):
            relative_name = job.get(stream_name, f"jobs/{job['id']}/{stream_name}.log")
            try:
                size = (controller.root / relative_name).stat().st_size
            except FileNotFoundError:
                size = 0
            running.output_offsets[stream_name] = size
        if job["state"] == "cancelling":
            running.final_state = "cancelled"
            running.final_reason = "cancelled"
        remaining = remaining_time_limit(job)
        if remaining is not None:
            running.time_limit_deadline = time.monotonic() + remaining
        controller.running[job["id"]] = running


def _rejected_job(
    spec: dict[str, Any], queue_order: int, job_id: str, exc: Exception
) -> dict[str, Any]:
    try:
        project_id = normalize_project_id(spec.get("project_id"))
    except ValueError:
        project_id = DEFAULT_PROJECT
    job = {
        "id": job_id or f"invalid-{queue_order}",
        "project_id": project_id,
        "name": str(spec.get("name", "invalid")),
        "state": "rejected",
        "submitted_at": str(spec.get("submitted_at", utc_now())),
        "queue_order": queue_order,
        "request_digest": job_identity_digest(spec),
        "request": spec.get("resources"),
        "assignment": None,
        "finished_at": utc_now(),
        "error": str(exc),
        "reason": "invalid_spec",
    }
    workflow_id, task_id = spec.get("workflow_id"), spec.get("task_id")
    if isinstance(workflow_id, str) and isinstance(task_id, str):
        job.update(
            {
                "workflow_id": workflow_id,
                "task_id": task_id,
                "needs": [],
                "wait_for": [],
                "blockers": [],
                "workflow_invalid": True,
            }
        )
    return job


def _mark_workflow_rejected(job: dict[str, Any], exc: Exception) -> None:
    job["workflow_invalid"] = True
    job["needs"] = []
    job["wait_for"] = []
    job["state"] = "rejected"
    job["finished_at"] = utc_now()
    job["reason"] = "invalid_workflow"
    job["error"] = str(exc)


def _recovery_policy(job: dict[str, Any]) -> dict[str, Any] | None:
    policy = job.get("recovery")
    return policy if isinstance(policy, dict) else None


def _mark_retry_exhaustion(job: dict[str, Any], reason: str) -> None:
    """Persist bounded retry exhaustion on the terminal predecessor."""

    mark_retry_exhaustion(job, reason)


def _recovery_successor_spec(
    predecessor: dict[str, Any], successor_id: str, request_id: str
) -> dict[str, Any]:
    """Copy only immutable task inputs into one deterministic retry spec."""

    spec = {
        "v": 1,
        "job_id": successor_id,
        "request_id": request_id,
        "name": predecessor.get("name", predecessor["task_id"]),
        # The predecessor loss event is durable before recovery admission, so
        # it provides a stable timestamp across a crash/replay window.
        "submitted_at": predecessor.get("finished_at")
        or predecessor.get("submitted_at")
        or utc_now(),
        "argv": copy.deepcopy(predecessor["argv"]),
        "cwd": predecessor["cwd"],
        "env": copy.deepcopy(predecessor.get("env", {})),
        "resources": copy.deepcopy(predecessor["request"]),
        "workflow_id": predecessor["workflow_id"],
        "task_id": predecessor["task_id"],
        "needs": copy.deepcopy(predecessor.get("needs", [])),
        "wait_for": copy.deepcopy(predecessor.get("wait_for", [])),
        "recovery": copy.deepcopy(predecessor["recovery"]),
    }
    project_id = job_project(predecessor)
    if project_id != DEFAULT_PROJECT:
        spec["project_id"] = project_id
    if job_priority(predecessor):
        spec["priority"] = job_priority(predecessor)
    if predecessor.get("inherit_slot") is True:
        spec["inherit_slot"] = True
    return spec


def _recovery_candidate(predecessor: dict[str, Any]) -> tuple[int, str, str] | None:
    """Return the deterministic successor due for the attempt's own terminal reason.

    Only the reason the attempt itself ended with is retryable. A later,
    unrelated event such as an allocation replacement never retries an attempt
    that ended for another reason (for example ``application_exit``).
    """

    workflow_id = predecessor.get("workflow_id")
    task_id = predecessor.get("task_id")
    reason = predecessor.get("reason")
    policy = _recovery_policy(predecessor)
    if (
        predecessor.get("state") not in {"lost", "failed"}
        or not isinstance(workflow_id, str)
        or not isinstance(task_id, str)
        or policy is None
        or not isinstance(reason, str)
        or reason not in policy.get("retry_on", [])
        or not all(key in predecessor for key in ("argv", "cwd", "request"))
    ):
        return None
    attempt = predecessor.get("attempt") if type(predecessor.get("attempt")) is int else 1
    max_attempts = policy.get("max_attempts")
    if type(max_attempts) is not int or attempt >= max_attempts:
        return None
    successor_attempt = attempt + 1
    project_id = job_project(predecessor)
    request_id = recovery_request_id(project_id, workflow_id, task_id, successor_attempt)
    return successor_attempt, request_id, create_job_id(request_id, project_id=project_id)


def _link_recovery_predecessor(
    controller: Controller,
    predecessor: dict[str, Any],
    successor_id: str,
    reason: str,
) -> None:
    """Repair and durably publish a predecessor's reverse lineage pointer."""

    if predecessor.get("successor_job_id") == successor_id:
        return
    predecessor["successor_job_id"] = successor_id
    emit(
        controller,
        "job.recovery_linked",
        job=predecessor,
        data={"successor_job_id": successor_id, "retry_reason": reason},
    )


def _admit_recovery_successor(
    controller: Controller,
    predecessor: dict[str, Any],
    successor_id: str,
    request_id: str,
    attempt: int,
    queue_order: int,
    prospective: dict[str, dict[str, Any]],
    reason: str,
    *,
    retry_lease_id: str | None = None,
) -> None:
    spec = _recovery_successor_spec(predecessor, successor_id, request_id)
    if retry_lease_id is not None:
        spec["retry_lease_id"] = retry_lease_id
    successor = job_from_spec(spec, queue_order)
    if retry_lease_id is not None:
        successor["retry_lease_id"] = retry_lease_id
    successor.update(
        {
            "attempt": attempt,
            "predecessor_job_id": predecessor["id"],
            "retry_reason": reason,
        }
    )
    if predecessor.get("dependency_gate_passed") is True:
        for key in (
            "dependency_gate_passed",
            "condition_satisfactions",
            "resolved_dependencies",
            "resolved_conditions",
        ):
            if key in predecessor:
                successor[key] = copy.deepcopy(predecessor[key])
    prospective[successor_id] = successor
    event_kind = _initial_job_event(controller, successor, prospective)
    write_request_record(controller.root, successor)
    if successor.get("state") in TERMINAL_JOB_STATES:
        record_terminal_result(controller, successor)
        event_kind = f"job.{successor['state']}"
    controller.state["jobs"][successor_id] = successor
    emit(
        controller,
        event_kind,
        job=successor,
        data={"predecessor_job_id": predecessor["id"], "retry_reason": reason},
    )
    _link_recovery_predecessor(controller, predecessor, successor_id, reason)
    record_request_receipt(controller.root, successor_id, job_identity_digest(spec))


def _recover_lost_workflow_jobs(controller: Controller) -> None:
    """Admit at most one deterministic successor for each eligible lost task.

    A task is eligible only when it was itself lost to an allocation
    replacement or incarnation change listed in its policy; evacuated attempts
    are recovered by their evacuation operation instead.
    """

    jobs = controller.state["jobs"]
    prospective = dict(jobs)
    next_order = max((int(job.get("queue_order", 0)) for job in jobs.values()), default=0)
    for predecessor in sorted(
        jobs.values(), key=lambda job: (int(job.get("queue_order", 0)), str(job["id"]))
    ):
        reason = predecessor.get("reason")
        if not isinstance(reason, str) or reason not in AUTO_RECOVERY_REASONS:
            continue
        candidate = _recovery_candidate(predecessor)
        if candidate is None:
            continue
        attempt, request_id, successor_id = candidate
        existing = jobs.get(successor_id)
        if existing is None:
            try:
                existing = find_archived_job(controller.root, successor_id)
            except (OSError, StorageError, TransientStorageError) as exc:
                _storage_notice(controller, "read_recovery_receipt", successor_id, exc)
                continue
        if existing is not None or predecessor.get("successor_job_id") == successor_id:
            _link_recovery_predecessor(controller, predecessor, successor_id, reason)
            continue
        _admit_recovery_successor(
            controller,
            predecessor,
            successor_id,
            request_id,
            attempt,
            next_order + 1,
            prospective,
            reason,
        )
        next_order += 1
    controller.state["next_queue_order"] = max(
        int(controller.state.get("next_queue_order", 0)), next_order
    )


def _evacuation_request(
    command: dict[str, Any], *, automatic: bool = False
) -> tuple[str, dict[str, Any], bool]:
    """Validate and canonicalize one evacuation command."""

    request_id = command.get("request_id")
    if not isinstance(request_id, str) or not request_id or "/" in request_id:
        raise ValueError("evacuation request_id must be a path-safe string")
    raw_scope = command.get("scope", {})
    if not isinstance(raw_scope, dict):
        raise TypeError("evacuation scope must be an object")
    if set(raw_scope) - {"job_id", "project_id", "workflow_id"}:
        raise ValueError("evacuation scope has unknown fields")
    scope = {
        key: value
        for key, value in raw_scope.items()
        if value is not None
    }
    if "job_id" in scope and ("project_id" in scope or "workflow_id" in scope):
        raise ValueError("job scope cannot include project or workflow")
    if "workflow_id" in scope and "project_id" not in scope:
        raise ValueError("workflow scope requires project_id")
    for key, value in scope.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"evacuation {key} must be a non-empty string")
    if "project_id" in scope:
        scope["project_id"] = normalize_project_id(scope["project_id"])
    resume_after = command.get("resume_after", False)
    if not isinstance(resume_after, bool):
        raise TypeError("evacuation resume_after must be boolean")
    raw_trigger = command.get("trigger")
    if raw_trigger is not None:
        if not isinstance(raw_trigger, dict) or set(raw_trigger) != {"task_id", "artifact_id"}:
            raise ValueError("evacuation trigger must contain task_id and artifact_id")
        if "job_id" in scope or "project_id" not in scope or "workflow_id" not in scope:
            raise ValueError("artifact-triggered evacuation requires project and workflow scope")
        trigger = {}
        for key in ("task_id", "artifact_id"):
            value = raw_trigger[key]
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > 256
                or any(ord(character) < 32 for character in value)
            ):
                raise ValueError(f"evacuation trigger {key} must be a non-empty string")
            trigger[key] = value
    else:
        trigger = None
    request = {
        "scope": scope,
        "resume_after": resume_after,
        "automatic": automatic,
    }
    if trigger is not None:
        request["trigger"] = trigger
    if command.get("kind") == "evacuate_to_hold":
        hold = command.get("retry_on_hold")
        if (
            "job_id" not in scope
            or not isinstance(hold, str)
            or not hold.isascii()
            or not hold.isdecimal()
        ):
            raise ValueError("retry_on_hold requires a single job and a numeric Slurm job ID")
        request["retry_on_hold"] = hold
    if command.get("kind") in {"evacuate_hold", "lease.swap"}:
        source = command.get("source_hold")
        if not isinstance(source, str) or not source.strip() or trigger or resume_after:
            raise ValueError("hold evacuation requires a source and cannot use --resume-after or a trigger")
        request["source_hold"] = source
        hold = command.get("retry_on_hold")
        if hold is not None or command.get("kind") == "lease.swap":
            if not isinstance(hold, str) or not hold.isascii() or not hold.isdecimal():
                raise ValueError("destination must be a numeric Slurm job ID")
            request["retry_on_hold"] = hold
        if command.get("kind") == "lease.swap":
            request["swap"] = True
    return request_id, request, resume_after


def _evacuation_matches_scope(job: dict[str, Any], scope: dict[str, str]) -> bool:
    if "job_id" in scope:
        return job.get("id") == scope["job_id"]
    if "project_id" in scope and job_project(job) != scope["project_id"]:
        return False
    return "workflow_id" not in scope or job.get("workflow_id") == scope["workflow_id"]


def _evacuation_emit(
    controller: Controller,
    evacuation: dict[str, Any],
    request: dict[str, Any],
    kind: str,
) -> None:
    request_id = evacuation["request_id"]
    controller.state["evacuation"] = copy.deepcopy(evacuation)
    controller.state.setdefault("evacuation_requests", {})[request_id] = copy.deepcopy(
        request
    )
    controller.state.setdefault("evacuation_history", {})[request_id] = copy.deepcopy(
        evacuation
    )
    emit(
        controller,
        kind,
        data={
            "request_id": request_id,
            "request": copy.deepcopy(request),
            "evacuation": copy.deepcopy(evacuation),
        },
    )


def _evacuation_cancel_emit(
    controller: Controller,
    evacuation: dict[str, Any],
    request: dict[str, Any],
    *,
    cancel_request_id: str,
    kind: str,
    cleared_drain: bool = False,
    set_current: bool = True,
    cancel_resume: bool | None = None,
) -> None:
    """Record an operator cancellation while retaining both request IDs."""

    evacuation_id = evacuation["request_id"]
    if set_current:
        controller.state["evacuation"] = copy.deepcopy(evacuation)
    controller.state.setdefault("evacuation_requests", {})[evacuation_id] = copy.deepcopy(
        request
    )
    controller.state.setdefault("evacuation_history", {})[evacuation_id] = copy.deepcopy(
        evacuation
    )
    if cancel_resume is None:
        cancel_resume = bool(evacuation.get("cancel_resume", False))
    controller.state.setdefault("evacuation_cancel_requests", {})[cancel_request_id] = {
        "evacuation_request_id": evacuation_id,
        "resume": cancel_resume,
    }
    emit(
        controller,
        kind,
        data={
            # Command outcomes are correlated by the cancellation command ID.
            "request_id": cancel_request_id,
            "cancel_request_id": cancel_request_id,
            "evacuation_request_id": evacuation_id,
            "cancel_request": {
                "evacuation_request_id": evacuation_id,
                "resume": cancel_resume,
            },
            "request": copy.deepcopy(request),
            "evacuation": copy.deepcopy(evacuation),
            "cleared_drain": cleared_drain,
        },
    )


def _clear_evacuation_drain(controller: Controller) -> bool:
    """Clear an evacuation drain, returning whether one was actually cleared."""

    cleared = bool(controller.state.get("draining"))
    if cleared:
        controller.state["draining"] = False
        controller.state["drain_requested"] = False
        if isinstance(controller.state.get("allocation"), dict):
            controller.state["allocation"]["state"] = "running"
    return cleared


def _evacuation_cancel(controller: Controller, command: dict[str, Any]) -> None:
    """Cancel one known evacuation without touching any target job."""

    cancel_request_id = command.get("request_id")
    evacuation_id = command.get("evacuation_request_id")
    if (
        not isinstance(cancel_request_id, str)
        or not cancel_request_id
        or "/" in cancel_request_id
        or len(cancel_request_id) > 200
    ):
        raise ValueError("evacuation cancellation request_id must be path-safe")
    if (
        not isinstance(evacuation_id, str)
        or not evacuation_id
        or "/" in evacuation_id
        or len(evacuation_id) > 200
    ):
        raise ValueError("evacuation_request_id must be path-safe")
    resume = command.get("resume", False)
    if not isinstance(resume, bool):
        raise TypeError("evacuation cancellation resume must be boolean")

    cancel_identity = {
        "evacuation_request_id": evacuation_id,
        "resume": resume,
    }
    known_cancel = controller.state.setdefault("evacuation_cancel_requests", {}).get(
        cancel_request_id
    )
    if known_cancel is not None and known_cancel != cancel_identity:
        raise StorageError(f"conflicting evacuation cancellation request ID {cancel_request_id!r}")

    request = controller.state.setdefault("evacuation_requests", {}).get(evacuation_id)
    history = controller.state.setdefault("evacuation_history", {}).get(evacuation_id)
    if not isinstance(request, dict) or not isinstance(history, dict):
        raise StorageError(f"unknown evacuation request ID {evacuation_id!r}")
    if resume and history.get("source_hold") is not None:
        raise ValueError("use lease resume to reopen the evacuated hold")
    current = controller.state.get("evacuation")
    if (
        isinstance(current, dict)
        and current.get("request_id") == evacuation_id
        and current.get("state") not in {"complete", "partial", "cancelled"}
    ):
        cancelled = copy.deepcopy(current)
        cancelled.update(
            {
                "state": "cancelled",
                "cancelled_at": utc_now(),
                "cancel_request_id": cancel_request_id,
                "cancel_resume": resume,
            }
        )
        cleared = _clear_evacuation_drain(controller) if resume else False
        _evacuation_cancel_emit(
            controller,
            cancelled,
            request,
            cancel_request_id=cancel_request_id,
            kind="evacuation.cancelled",
            cleared_drain=cleared,
        )
        return

    # A terminal operation is immutable. Replay its exact historical image;
    # only an explicit --resume may clear a drain left by a partial operation.
    if history.get("state") in {"complete", "partial", "cancelled"}:
        _evacuation_cancel_emit(
            controller,
            copy.deepcopy(history),
            request,
            cancel_request_id=cancel_request_id,
            kind="evacuation.cancel_replayed",
            set_current=(
                not isinstance(current, dict)
                or current.get("request_id") == evacuation_id
            ),
            cancel_resume=resume,
        )
        return
    raise StorageError(f"evacuation request ID {evacuation_id!r} is not cancellable")


def _evacuation_targets(
    controller: Controller, request_id: str, scope: dict[str, str], requested_at: str,
    *, source_lease_id: str | None = None, move_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    targets: dict[str, dict[str, Any]] = {}
    for job in sorted(
        controller.state["jobs"].values(),
        key=lambda candidate: (int(candidate.get("queue_order", 0)), str(candidate["id"])),
    ):
        if (
            job.get("state") != "running"
            or job_lease_id(job) != source_lease_id
            or is_system_job(job)
            or not _evacuation_matches_scope(job, scope)
            or (move_ids is not None and job["id"] not in move_ids)
        ):
            continue
        policy = job.get("recovery") if isinstance(job.get("recovery"), dict) else None
        evacuation_policy = policy.get("evacuation") if policy else None
        target = {
            "job_id": job["id"],
            "request_id": request_id,
            "outcome": "pending",
            "requested_at": requested_at,
            "assignment": copy.deepcopy(job.get("assignment")),
            "launch_token": job.get("launch_token"),
            "allocation_incarnation_sha256": job.get("allocation_incarnation_sha256"),
        }
        if not isinstance(evacuation_policy, dict):
            target.update({"outcome": "not_restartable", "reason": "no_evacuation_policy"})
        else:
            target.update(
                {
                    "signal": evacuation_policy["signal"],
                    "grace_seconds": evacuation_policy["grace_seconds"],
                    "deadline_at": (
                        datetime.fromisoformat(requested_at) + timedelta(
                            seconds=evacuation_policy["grace_seconds"]
                        )
                    ).astimezone(UTC).isoformat(timespec="seconds"),
                }
            )
        targets[job["id"]] = target
    return targets


def _artifact_trigger_evidence(
    controller: Controller, request: dict[str, Any]
) -> dict[str, Any] | None:
    trigger = request.get("trigger")
    scope = request.get("scope")
    if not isinstance(trigger, dict) or not isinstance(scope, dict):
        return None
    retained = request.get("trigger_evidence")
    if isinstance(retained, dict):
        publication = retained.get("publication")
        if (
            isinstance(publication, dict)
            and publication.get("artifact_id") == trigger.get("artifact_id")
            and isinstance(retained.get("producer_event_id"), str)
        ):
            return copy.deepcopy(retained)
    candidates = list(controller.state.get("jobs", {}).values())
    project_id = scope.get("project_id")
    workflow_id = scope.get("workflow_id")
    if isinstance(project_id, str) and isinstance(workflow_id, str):
        try:
            candidates.extend(_archived_workflow_jobs(controller, project_id, workflow_id) or [])
        except (OSError, StorageError, TransientStorageError):
            pass
    for job in candidates:
        if (
            job_project(job) != scope.get("project_id")
            or job.get("workflow_id") != scope.get("workflow_id")
            or job.get("task_id") != trigger.get("task_id")
        ):
            continue
        expected_token = job.get("launch_token")
        for evidence in _artifact_evidence(job):
            publication = evidence["publication"]
            if publication.get("artifact_id") != trigger.get("artifact_id"):
                continue
            source = evidence.get("source")
            if not isinstance(source, dict):
                continue
            if isinstance(expected_token, str) and source.get("launch_token") != expected_token:
                continue
            return {
                "producer_job_id": job.get("id"),
                "producer_event_id": evidence.get("producer_event_id"),
                "publication": copy.deepcopy(publication),
            }
    return None


def _activate_armed_evacuation(controller: Controller) -> None:
    evacuation = controller.state.get("evacuation")
    if not isinstance(evacuation, dict) or evacuation.get("state") != "armed":
        return
    request_id = evacuation.get("request_id")
    request = controller.state.setdefault("evacuation_requests", {}).get(request_id)
    if not isinstance(request_id, str) or not isinstance(request, dict):
        return
    evidence = _artifact_trigger_evidence(controller, request)
    if evidence is None:
        return
    requested_at = utc_now()
    active = {
        "v": 1,
        "request_id": request_id,
        "state": "requested",
        "scope": copy.deepcopy(request["scope"]),
        "resume_after": request["resume_after"],
        "automatic": request["automatic"],
        "requested_at": requested_at,
        "targets": _evacuation_targets(controller, request_id, request["scope"], requested_at),
        "trigger": copy.deepcopy(request.get("trigger")),
        "trigger_evidence": evidence,
    }
    controller.state["draining"] = True
    controller.state["drain_requested"] = True
    controller.state["allocation"]["state"] = "draining"
    _evacuation_emit(controller, active, request, "evacuation.requested")


def _evacuation_destination(controller: Controller, request: dict[str, Any]) -> dict[str, str]:
    hold = request.get("retry_on_hold")
    if hold is None:
        return {}
    job = controller.state["jobs"][request["scope"]["job_id"]]
    if job.get("state") != "running" or job_lease_id(job) is not None or is_system_job(job):
        raise ValueError("the evacuation target must be running on the primary allocation")
    retry = {**job, "state": "failed", "reason": "evacuated"}
    if _recovery_candidate(retry) is None:
        raise ValueError("the evacuation target cannot retry")
    lease = find_lease(controller, hold)
    if lease is None or lease.get("kind") != "attached" or not lease_accepts(
        lease,
        ResourceRequest.from_dict(job["request"]),
        job_project(job),
        time.time(),
        settings=controller.lease_settings,
        untimed_margin_seconds=controller.drain_before_end_seconds,
    ):
        raise ValueError(f"attached hold {hold} cannot run the evacuation retry")
    view = controller.lease_steps.get(lease["lease_id"])
    if view is not None and view.ended:
        raise ValueError(f"attached hold {hold} has ended")
    return {"retry_on_hold": hold, "retry_lease_id": lease["lease_id"]}


def _start_hold_evacuation(controller, operation, request, hold, *, move_ids=None) -> None:
    requested_at = utc_now()
    operation.update(
        state="requested", requested_at=requested_at,
        targets=_evacuation_targets(
            controller, operation["request_id"], request["scope"], requested_at,
            source_lease_id=hold.get("lease_id"), move_ids=move_ids,
        ),
    )
    job_id = request["scope"].get("job_id")
    if job_id is not None and job_id not in operation["targets"]:
        raise ValueError("evacuation target is not running on the source hold")
    if move_ids is None and request.get("retry_on_hold"):
        lease = find_lease(controller, request["retry_on_hold"])
        if lease is None or lease is hold or lease.get("kind") != "attached":
            raise ValueError("destination must be a different attached hold")
        jobs = [controller.state["jobs"][job_id] for job_id in operation["targets"]]
        if any(_recovery_candidate({**job, "state": "failed", "reason": "evacuated"}) is None
               for job in jobs):
            raise ValueError("a selected job cannot retry")
        if lease.get("state") != "running" or lease.get("draining"):
            raise ValueError("destination cannot run the selected retries")
        _, blockers = plan_retry_placements(
            controller.state, lease, jobs, time.time(), controller.lease_settings,
        )
        if blockers:
            raise ValueError("destination cannot run the selected retries")
        operation["retry_lease_id"] = lease["lease_id"]
    set_hold_drain(controller, hold, True)
    _evacuation_emit(controller, operation, request, "evacuation.requested")


def _begin_hold_evacuation(controller, request_id, request) -> None:
    hold = active_source_hold(controller.state, request["source_hold"])
    operation = {
        "v": 1, "request_id": request_id, "scope": request["scope"],
        "source_hold": hold.get("slurm_job_id") or hold.get("id"),
        "source_lease_id": hold.get("lease_id"), "targets": {}, "resume_after": False,
    }
    if not request.get("swap"):
        _start_hold_evacuation(controller, operation, request, hold)
        return
    plan = swap_plan(
        controller.state, request["source_hold"], request["retry_on_hold"],
        time.time(), settings=controller.lease_settings,
    )
    operation.update(state="awaiting_hold", swap=True, plan=plan, requested_at=utc_now())
    _evacuation_emit(controller, operation, request, "evacuation.awaiting_hold")
    controller.last_swap_check = float("-inf")


def _advance_waiting_swap(controller, operation, request) -> None:
    if time.monotonic() - controller.last_swap_check < 5:
        return
    controller.last_swap_check = time.monotonic()
    source = operation["source_lease_id"] or operation["source_hold"]
    destination = request["retry_on_hold"]
    try:
        hold = active_source_hold(controller.state, source)
        now = time.time()
        plan = swap_plan(
            controller.state, source, destination, now, settings=controller.lease_settings
        )
        lease = find_lease(controller, destination)
        if lease is None or lease.get("state") == "ended":
            observed = lease_job(destination)
            if observed.terminal:
                raise ValueError("replacement hold ended before the swap")
            if observed.state == "RUNNING":
                check_idle_holds([destination])
                attach = attach_lease(controller, {
                    "slurm_job_id": destination, "projects": hold.get("projects"),
                })
                if attach["state"] not in {"attached", "already_attached"}:
                    raise ValueError(str(attach.get("reason") or "cannot attach replacement hold"))
                plan = swap_plan(
                    controller.state, source, destination, time.time(),
                    settings=controller.lease_settings,
                )
    except (OSError, subprocess.SubprocessError):
        return  # An unavailable Slurm query is not proof the hold ended.
    except ValueError as exc:
        operation.update(state="partial", reason=str(exc))
        _evacuation_emit(controller, operation, request, "evacuation.partial")
        return
    if plan["state"] != "ready" or plan["starting"]:
        if operation.get("plan") != plan:
            operation["plan"] = plan
            _evacuation_emit(controller, operation, request, "evacuation.awaiting_hold")
        return
    operation.update(plan=plan, retry_lease_id=plan["retry_lease_id"])
    _start_hold_evacuation(controller, operation, request, hold, move_ids=set(plan["move"]))


def _begin_evacuation(
    controller: Controller,
    command: dict[str, Any],
    *,
    automatic: bool = False,
) -> None:
    request_id, request, resume_after = _evacuation_request(
        command, automatic=automatic
    )
    stored_request = controller.state.setdefault("evacuation_requests", {}).get(request_id)
    if stored_request is not None:
        if stored_request != request:
            raise StorageError(f"conflicting evacuation request ID {request_id!r}")
        current = controller.state.get("evacuation_history", {}).get(request_id)
        if isinstance(current, dict):
            emit(
                controller,
                "evacuation.replayed",
                data={
                    "request_id": request_id,
                    "request": copy.deepcopy(request),
                    "evacuation": copy.deepcopy(current),
                },
            )
        return
    current = controller.state.get("evacuation")
    if isinstance(current, dict) and current.get("state") not in {
        "complete",
        "partial",
        "cancelled",
    }:
        raise StorageError("another evacuation is already in progress")
    scope = request["scope"]
    if "job_id" in scope and scope["job_id"] not in controller.state["jobs"]:
        raise KeyError(f"unknown job {scope['job_id']}")
    if request.get("source_hold") is not None:
        _begin_hold_evacuation(controller, request_id, request)
        return
    destination = _evacuation_destination(controller, request)
    requested_at = utc_now()
    if request.get("trigger") is not None:
        evacuation = {
            "v": 1,
            "request_id": request_id,
            "state": "armed",
            "scope": copy.deepcopy(scope),
            "resume_after": resume_after,
            "automatic": automatic,
            "requested_at": requested_at,
            "targets": {},
            "trigger": copy.deepcopy(request["trigger"]),
        }
        _evacuation_emit(controller, evacuation, request, "evacuation.armed")
        _activate_armed_evacuation(controller)
        return
    evacuation = {
        "v": 1,
        "request_id": request_id,
        "state": "requested",
        "scope": copy.deepcopy(scope),
        "resume_after": resume_after,
        "automatic": automatic,
        "requested_at": requested_at,
        "targets": _evacuation_targets(controller, request_id, scope, requested_at),
        **destination,
    }
    # Draining is part of the request transaction and precedes target
    # selection/signalling.  Running jobs retain their assignments.
    controller.state["draining"] = True
    controller.state["drain_requested"] = True
    controller.state["allocation"]["state"] = "draining"
    _evacuation_emit(controller, evacuation, request, "evacuation.requested")


def _signal_receipt_path(controller: Controller, job_id: str, request_id: str) -> Path:
    digest = hashlib.sha256(request_id.encode()).hexdigest()[:24]
    return controller.root / "provenance" / job_id / f"evacuation-{digest}.signal.json"


def _signal_receipt(
    controller: Controller, job: dict[str, Any], target: dict[str, Any]
) -> dict[str, Any] | None:
    source = _signal_receipt_path(controller, job["id"], target["request_id"])
    if not source.exists():
        return None
    record, _ = read_immutable_json(source)
    if not isinstance(record, dict):
        raise StorageError(f"invalid evacuation signal receipt {source}")
    expected = {
        "v": 1,
        "request_id": target["request_id"],
        "job_id": job["id"],
        "launch_token": job.get("launch_token"),
        "assignment": copy.deepcopy(job.get("assignment")),
        "allocation_incarnation_sha256": job.get("allocation_incarnation_sha256"),
        "signal": target.get("signal"),
        "target_step": target.get("target_step"),
        "target_pid": target.get("target_pid"),
    }
    if record != expected:
        raise StorageError(f"evacuation signal receipt identity changed {source}")
    return record


def _write_signal_receipt(
    controller: Controller, job: dict[str, Any], target: dict[str, Any]
) -> None:
    source = _signal_receipt_path(controller, job["id"], target["request_id"])
    record = {
        "v": 1,
        "request_id": target["request_id"],
        "job_id": job["id"],
        "launch_token": job.get("launch_token"),
        "assignment": copy.deepcopy(job.get("assignment")),
        "allocation_incarnation_sha256": job.get("allocation_incarnation_sha256"),
        "signal": target.get("signal"),
        "target_step": target.get("target_step"),
        "target_pid": target.get("target_pid"),
    }
    try:
        create_immutable_json(source, record)
    except FileExistsError:
        stored, _ = read_immutable_json(source)
        if stored != record:
            raise StorageError(f"conflicting evacuation signal receipt {source}")


def _owned_slurm_step(controller: Controller, job: dict[str, Any]) -> str:
    view = step_snapshot(controller, job)
    leased = job_lease_id(job) is not None
    if view.ended or not view.slurm_job_id or (view.query_error and not leased):
        raise StorageError(f"cannot verify live Slurm steps for {job['id']}")
    expected = job.get("slurm_step_id")
    token = job.get("launch_token")
    steps = live_steps(view.slurm_job_id) if leased else view.steps
    matches = [
        step
        for step in steps
        if (token and step.name == token) or (not leased and expected and step.step_id == expected)
    ]
    matches = list({step.step_id: step for step in matches}.values())
    if len(matches) != 1:
        raise StorageError(f"cannot prove one owned Slurm step for {job['id']}")
    prefix = f"{view.slurm_job_id}."
    step_id = matches[0].step_id
    suffix = step_id.removeprefix(prefix)
    if not step_id.startswith(prefix) or not suffix.isascii() or not suffix.isdecimal():
        raise StorageError(f"invalid owned Slurm step for {job['id']}")
    return step_id


def _target_identity_valid(
    controller: Controller, job: dict[str, Any], target: dict[str, Any]
) -> bool:
    if job.get("state") != "running" or job.get("assignment") != target.get("assignment"):
        return False
    if controller.launcher == "slurm":
        incarnation = controller.allocation_incarnation
        lease_id = job_lease_id(job)
        if lease_id is not None:
            lease = controller.state.get("leases", {}).get(lease_id) or {}
            try:
                incarnation = AllocationIncarnation.from_dict(lease.get("incarnation"))
            except (ValueError, TypeError):
                return False
        return bool(
            isinstance(job.get("launch_token"), str)
            and incarnation is not None
            and job.get("allocation_incarnation_sha256") == incarnation.fingerprint_sha256
            and target.get("launch_token") == job.get("launch_token")
            and target.get("allocation_incarnation_sha256") == incarnation.fingerprint_sha256
        )
    running = controller.running.get(job["id"])
    return running is not None and running.process is not None


def _signal_evacuation_target(
    controller: Controller, evacuation: dict[str, Any], target: dict[str, Any]
) -> None:
    job = controller.state["jobs"].get(target["job_id"])
    if not isinstance(job, dict):
        target.update({"outcome": "lost", "reason": "job_missing"})
        return
    if job.get("state") == "succeeded":
        target["outcome"] = "completed"
        return
    if not _target_identity_valid(controller, job, target):
        target.update({"outcome": "lost", "reason": "launch_identity_changed"})
        return
    target_step = None
    target_pid = None
    if controller.launcher == "slurm":
        try:
            target_step = _owned_slurm_step(controller, job)
        except (StorageError, ValueError, OSError, subprocess.SubprocessError) as exc:
            target.update({"outcome": "lost", "reason": f"signal_target_invalid:{exc}"})
            return
    else:
        process = controller.running[job["id"]].process
        target_pid = process.pid if process is not None else None
    # Recompute the exact owned target before receipt validation.  If the
    # process crashed after the immutable receipt but before the signalling
    # event/snapshot, replay must validate against the same identity that was
    # durably recorded rather than treating missing projection fields as a
    # conflict.
    target.update({"target_step": target_step, "target_pid": target_pid})
    receipt = _signal_receipt(controller, job, target)
    if receipt is not None:
        target.update({"outcome": "waiting", "signal_replayed": True})
        evacuation["state"] = "waiting"
        request = controller.state.setdefault("evacuation_requests", {})[evacuation["request_id"]]
        _evacuation_emit(controller, evacuation, request, "evacuation.waiting")
        return
    target.update(
        {
            "outcome": "signalling",
            "signal_decided_at": utc_now(),
            "target_step": target_step,
            "target_pid": target_pid,
        }
    )
    request = controller.state.setdefault("evacuation_requests", {})[evacuation["request_id"]]
    # The immutable receipt and signalling event are both durable before the
    # external signal. A crash in either window therefore cannot authorize a
    # replayed signal; the target may conservatively time out and remain
    # drained if delivery was not confirmed.
    _write_signal_receipt(controller, job, target)
    _evacuation_emit(controller, evacuation, request, "evacuation.signalling")
    ensure_committed(controller)
    try:
        if controller.launcher == "slurm":
            job["slurm_step_id"] = target_step
            signal_step(step_snapshot(controller, job).slurm_job_id, target_step, target["signal"])
        else:
            running = controller.running[job["id"]]
            signal_process(running.process, signal.Signals.SIGUSR1)
    except (KeyboardInterrupt, SystemExit):
        # The pre-side-effect receipt makes replay at-most-once regardless of
        # whether the signal was delivered before this process stopped.
        raise
    except (OSError, StorageError, ValueError, subprocess.SubprocessError) as exc:
        target.update({"outcome": "lost", "reason": f"signal_failed:{exc}"})
        _evacuation_emit(controller, evacuation, request, "evacuation.target_failed")
        return
    target.update({"outcome": "waiting", "signalled_at": utc_now()})
    evacuation["state"] = "waiting"
    _evacuation_emit(controller, evacuation, request, "evacuation.waiting")


def _evacuation_target_terminal(
    controller: Controller, evacuation: dict[str, Any], target: dict[str, Any]
) -> None:
    job = controller.state["jobs"].get(target["job_id"])
    if not isinstance(job, dict):
        target.update({"outcome": "lost", "reason": "job_missing"})
        return
    state = job.get("state")
    if state == "succeeded":
        target["outcome"] = "completed"
        return
    if state == "failed" and job.get("reason") == "evacuated":
        candidate = _recovery_candidate(job)
        if candidate is None:
            _mark_retry_exhaustion(job, "evacuated")
            target.update({"outcome": "lost", "reason": "not_restartable"})
            return
        attempt, request_id, successor_id = candidate
        existing = controller.state["jobs"].get(successor_id)
        if existing is None:
            existing = find_archived_job(controller.root, successor_id)
        if existing is None:
            next_order = max(
                (int(item.get("queue_order", 0)) for item in controller.state["jobs"].values()),
                default=0,
            )
            _admit_recovery_successor(
                controller,
                job,
                successor_id,
                request_id,
                attempt,
                next_order + 1,
                dict(controller.state["jobs"]),
                "evacuated",
                retry_lease_id=evacuation.get("retry_lease_id"),
            )
        _link_recovery_predecessor(controller, job, successor_id, "evacuated")
        target.update({"outcome": "retry_queued", "successor_job_id": successor_id})
        return
    if state in TERMINAL_JOB_STATES:
        target.update({"outcome": "lost", "reason": f"job_{state}"})


def _swap_retry_readiness(controller, operation, lease, now) -> tuple[bool, str | None]:
    jobs = controller.state["jobs"]
    ready = True
    for target in operation["targets"].values():
        retry_id = target.get("successor_job_id")
        if retry_id is None:
            continue
        retry = jobs.get(retry_id) or find_archived_job(controller.root, retry_id) or {}
        state = retry.get("state")
        if state in {"running", "finishing", "succeeded"} and job_lease_id(retry) == lease["lease_id"]:
            continue
        if state is None or state in TERMINAL_JOB_STATES:
            return False, f"retry {retry_id} did not start successfully on the replacement"
        if state in {"queued", "blocked"}:
            reason = lease_placement_reason(
                lease, ResourceRequest.from_dict(retry["request"]), job_project(retry),
                now, settings=controller.lease_settings,
                untimed_margin_seconds=controller.drain_before_end_seconds,
            )
            if reason is not None:
                return False, f"retry {retry_id} cannot start on the replacement: {reason}"
        ready = False
    return ready, None


def _finish_swap(controller, operation, request) -> None:
    jobs = controller.state["jobs"]
    lease = controller.state.get("leases", {}).get(operation["retry_lease_id"]) or {}
    now = time.time()
    end = parse_time(lease.get("end_at"))
    if lease.get("state") != "running" or lease.get("draining") or (end is not None and end <= now):
        ready, failure = False, "replacement hold stopped accepting work"
    else:
        ready, failure = _swap_retry_readiness(controller, operation, lease, now)
    for job_id in operation["plan"]["finish_on_source"]:
        job = jobs.get(job_id) or find_archived_job(controller.root, job_id) or {}
        if not job or (job["state"] in TERMINAL_JOB_STATES and job["state"] != "succeeded"):
            failure = failure or f"job {job_id} did not finish successfully on the source"
            break
    old_id = operation["source_lease_id"]
    if failure is not None:
        operation.update(state="partial", reason=failure)
    elif not ready or any(
        job["state"] in ACTIVE_JOB_STATES and not is_system_job(job) and job_lease_id(job) == old_id
        for job in jobs.values()
    ):
        return
    else:
        source = controller.state.get("leases", {}).get(old_id)
        if source is not None and source.get("state") != "ended":
            release_lease(controller, {"lease_id": old_id})
            operation["state"] = "releasing_source"
        else:
            operation["state"] = "complete"
    _evacuation_emit(controller, operation, request, f"evacuation.{operation['state']}")


def _advance_evacuation(controller: Controller) -> None:
    evacuation = controller.state.get("evacuation")
    if (
        not isinstance(evacuation, dict)
        or evacuation.get("state") in {"armed", "complete", "partial", "cancelled"}
    ):
        return
    request_id = evacuation.get("request_id")
    request = controller.state.setdefault("evacuation_requests", {}).get(request_id)
    if not isinstance(request_id, str) or not isinstance(request, dict):
        return
    if evacuation["state"] == "awaiting_hold":
        _advance_waiting_swap(controller, evacuation, request)
        return
    if evacuation["state"] == "placing":
        _finish_swap(controller, evacuation, request)
        return
    if evacuation["state"] == "releasing_source":
        source = controller.state.get("leases", {}).get(evacuation["source_lease_id"])
        if source is None or source.get("state") == "ended":
            evacuation["state"] = "complete"
            _evacuation_emit(controller, evacuation, request, "evacuation.complete")
        return
    for target in evacuation.get("targets", {}).values():
        if not isinstance(target, dict):
            continue
        if target.get("outcome") in {"pending", "signalling"}:
            _signal_evacuation_target(controller, evacuation, target)
        if target.get("outcome") in {"waiting", "checkpointed"}:
            _evacuation_target_terminal(controller, evacuation, target)
            if target.get("outcome") in {"waiting", "checkpointed"}:
                deadline = target.get("deadline_at")
                if isinstance(deadline, str):
                    try:
                        expired = datetime.now(UTC) >= datetime.fromisoformat(deadline)
                    except ValueError:
                        expired = True
                    if expired:
                        target.update({"outcome": "timed_out", "reason": "grace_expired"})
    outcomes = [
        target.get("outcome")
        for target in evacuation.get("targets", {}).values()
        if isinstance(target, dict)
    ]
    if all(outcome in {"completed", "retry_queued"} for outcome in outcomes):
        if evacuation.get("swap"):
            evacuation["state"] = "placing"
            _evacuation_emit(controller, evacuation, request, "evacuation.placing")
            return
        evacuation["state"] = "complete"
        if evacuation.get("resume_after"):
            controller.state["draining"] = False
            controller.state["drain_requested"] = False
            controller.state["allocation"]["state"] = "running"
        _evacuation_emit(controller, evacuation, request, "evacuation.complete")
    elif outcomes and all(outcome in EVACUATION_TERMINAL_OUTCOMES for outcome in outcomes):
        evacuation["state"] = "partial"
        _evacuation_emit(controller, evacuation, request, "evacuation.partial")


def _resolution_workflow_jobs(
    jobs: Iterable[dict[str, Any]], project_id: str, workflow_id: str
) -> list[dict[str, Any]]:
    """Select one workflow, removing invalid edges from rejected task records."""

    selected = select_task_attempts(jobs)
    resolution_jobs = []
    for (candidate_project, candidate_workflow, _), candidate in selected.items():
        if candidate_project != project_id or candidate_workflow != workflow_id:
            continue
        if candidate.get("workflow_invalid"):
            candidate = {**candidate, "needs": [], "wait_for": []}
        resolution_jobs.append(candidate)
    return resolution_jobs


def _storage_notice(controller: Controller, operation: str, item: str, exc: Exception) -> None:
    """Publish one contained storage failure without stopping the controller."""

    emit(
        controller,
        "notice",
        data={
            "kind": "storage.item_skipped",
            "operation": operation,
            "item": item,
            "error": str(exc),
        },
    )


def _archived_workflow_jobs(
    controller: Controller, project_id: str, workflow_id: str
) -> list[dict[str, Any]] | None:
    """Load a workflow archive while surfacing only the bad entries."""

    try:
        return list_archived_workflow(
            controller.root,
            workflow_id,
            project_id=project_id,
            on_error=lambda source, exc: _storage_notice(
                controller, "read_workflow_archive", source.name, exc
            ),
        )
    except TransientStorageError as exc:
        _storage_notice(controller, "read_workflow_archive", f"{project_id}/{workflow_id}", exc)
        return None


def _stage_job(
    spec: dict[str, Any],
    queue_order: int,
    prospective: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build one non-public admission decision against earlier requests."""

    job_id = str(spec.get("job_id", ""))
    try:
        job = job_from_spec(spec, queue_order)
    except Exception as exc:
        return _rejected_job(spec, queue_order, job_id, exc)

    try:
        # Missing upstream tasks are valid during asynchronous submission; this
        # first pass checks only the task's own shape and self-dependencies.
        validate_workflows([job])
    except WorkflowError as exc:
        _mark_workflow_rejected(job, exc)
        return job

    if _late_artifact_wait_is_unavailable(job, prospective):
        _mark_workflow_rejected(
            job,
            WorkflowError(
                "artifact waits must be declared before publication; "
                "exact evidence is no longer retained"
            ),
        )
        return job

    workflow_id = job.get("workflow_id")
    task_id = job.get("task_id")
    project_id = job_project(job)
    duplicate = (
        select_task_attempts(prospective.values()).get((project_id, workflow_id, task_id))
        if isinstance(workflow_id, str) and isinstance(task_id, str)
        else None
    )
    duplicate_state = duplicate.get("state") if duplicate is not None else None
    if (
        duplicate is not None
        and not duplicate.get("workflow_invalid")
        and (duplicate_state not in TERMINAL_JOB_STATES or duplicate_state == "succeeded")
    ):
        _mark_workflow_rejected(
            job,
            WorkflowError(f"duplicate task_id {job.get('task_id')!r} in workflow {workflow_id!r}"),
        )
        return job

    if isinstance(workflow_id, str) and isinstance(task_id, str):
        prior_attempts = [
            (candidate["attempt"] if type(candidate.get("attempt")) is int else 1)
            for candidate in prospective.values()
            if job_project(candidate) == project_id
            and candidate.get("workflow_id") == workflow_id
            and candidate.get("task_id") == task_id
        ]
        job["attempt"] = (
            max(
                prior_attempts,
                default=0,
            )
            + 1
        )

    if workflow_id is not None:
        candidates = [
            candidate
            for candidate in _resolution_workflow_jobs(
                prospective.values(), project_id, workflow_id
            )
            if candidate.get("task_id") != task_id
        ]
        try:
            validate_workflows([*candidates, job])
        except WorkflowError as exc:
            # Reject the request which closes a cycle, not the whole workflow.
            _mark_workflow_rejected(job, exc)
    return job


def _slot_handoff(
    job: dict[str, Any], jobs: dict[str, dict[str, Any]]
) -> dict[str, Any] | None:
    """Return the slot an ``inherit_slot`` task inherits from its last upstream.

    The upstream task that finished last is the one this task was waiting on
    alone; its nodes are the freed resources. The hand-off lapses
    ``SLOT_HANDOFF_SECONDS`` after that task finished.
    """

    if job.get("inherit_slot") is not True:
        return None
    finished = [
        upstream
        for upstream in (
            jobs.get(str(item.get("job_id")))
            for item in job.get("resolved_dependencies") or []
        )
        if isinstance(upstream, dict)
        and isinstance(upstream.get("finished_at"), str)
        and isinstance(upstream.get("last_assignment"), dict)
    ]
    if not finished:
        return None
    source = max(finished, key=lambda upstream: str(upstream["finished_at"]))
    try:
        finished_at = datetime.fromisoformat(source["finished_at"])
        assignment = Assignment.from_dict(source["last_assignment"])
    except (KeyError, TypeError, ValueError):
        return None
    until = finished_at + timedelta(seconds=SLOT_HANDOFF_SECONDS)
    if until <= datetime.now(UTC):
        return None
    return {
        "job_id": source["id"],
        "lease_id": assignment.lease_id,
        "nodes": sorted({item.node for item in assignment.reservations}),
        "until": until.astimezone(UTC).isoformat(timespec="milliseconds"),
    }


def _resolved_dependency_ids(
    job: dict[str, Any], workflow_jobs: Iterable[dict[str, Any]]
) -> list[dict[str, str]]:
    """Bind logical dependencies to the concrete attempts used at launch."""

    selected = select_task_attempts(workflow_jobs)
    project_id = job_project(job)
    workflow_id = str(job.get("workflow_id") or "")
    result = []
    for need in job.get("needs") or []:
        dependency = selected.get((project_id, workflow_id, str(need.get("task_id") or "")))
        if dependency is not None:
            result.append(
                {
                    "task_id": str(need["task_id"]),
                    "job_id": str(dependency["id"]),
                    "condition": str(need["condition"]),
                }
            )
    return result


def _resolved_condition_evidence(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Return satisfied evidence in the immutable declaration order."""

    evidence = {
        (item.get("task_id"), item.get("artifact_id")): item
        for item in job.get("condition_satisfactions") or []
        if isinstance(item, dict)
    }
    return [
        copy.deepcopy(evidence[(task_id, artifact_id)])
        for task_id, artifact_id in artifact_conditions(job)
        if (task_id, artifact_id) in evidence
    ]


def _condition_evidence(
    *,
    producer: dict[str, Any],
    publication: dict[str, Any],
    producer_event_id: str,
    occurred_at: str,
    queue_event_id: str | None = None,
) -> dict[str, Any]:
    result = {
        "kind": "artifact",
        "task_id": producer["task_id"],
        "artifact_id": publication["artifact_id"],
        "producer_job_id": producer["id"],
        "producer_event_id": producer_event_id,
        "occurred_at": occurred_at,
        "publication": copy.deepcopy(publication),
    }
    if queue_event_id is not None:
        result["queue_event_id"] = queue_event_id
    return result


def _remember_condition(job: dict[str, Any], evidence: dict[str, Any]) -> bool:
    """Attach one immutable condition result, returning whether it was new."""

    identity = (evidence["task_id"], evidence["artifact_id"])
    satisfactions = job.setdefault("condition_satisfactions", [])
    if any(
        isinstance(item, dict) and (item.get("task_id"), item.get("artifact_id")) == identity
        for item in satisfactions
    ):
        return False
    satisfactions.append(copy.deepcopy(evidence))
    return True


def _artifact_attempts(
    workflow_jobs: Iterable[dict[str, Any]],
    project_id: str,
    workflow_id: str,
    task_id: str,
) -> list[dict[str, Any]]:
    """Return every valid logical producer attempt, newest evidence first."""

    attempts = [
        candidate
        for candidate in workflow_jobs
        if (
            not candidate.get("workflow_invalid")
            and job_project(candidate) == project_id
            and candidate.get("workflow_id") == workflow_id
            and candidate.get("task_id") == task_id
        )
    ]
    return sorted(
        attempts,
        key=lambda candidate: (
            int(candidate.get("attempt", 1))
            if type(candidate.get("attempt")) is int
            else 1,
            int(candidate.get("queue_order", 0))
            if type(candidate.get("queue_order")) is int
            else 0,
            str(candidate.get("id", "")),
        ),
        reverse=True,
    )


def _late_artifact_wait_is_unavailable(
    job: dict[str, Any], prospective: dict[str, dict[str, Any]]
) -> bool:
    """Reject a consumer attached after terminal evidence has expired."""

    workflow_id = job.get("workflow_id")
    if not isinstance(workflow_id, str):
        return False
    for task_id, artifact_id in artifact_conditions(job):
        attempts = _artifact_attempts(
            prospective.values(), job_project(job), workflow_id, task_id
        )
        if not attempts:
            continue
        if any(
            item["publication"].get("artifact_id") == artifact_id
            for producer in attempts
            for item in _artifact_evidence(producer)
        ):
            continue
        if attempts[0].get("state") in TERMINAL_JOB_STATES:
            return True
    return False


def _artifact_evidence(producer: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield durable and legacy artifact projections for one producer."""

    for item in reversed(list(producer.get("artifact_evidence") or [])):
        if not isinstance(item, dict):
            continue
        publication = item.get("publication")
        if not isinstance(publication, dict):
            continue
        try:
            publication = artifact_publication({"publication": publication})
        except ValueError:
            continue
        if publication is None:
            continue
        yield {
            "publication": publication,
            "producer_event_id": item.get("producer_event_id"),
            "occurred_at": item.get("occurred_at"),
            "source": copy.deepcopy(item.get("source")),
        }
    for item in reversed(list(producer.get("artifact_condition_evidence") or [])):
        if not isinstance(item, dict):
            continue
        publication = item.get("publication")
        if not isinstance(publication, dict):
            continue
        try:
            publication = artifact_publication({"publication": publication})
        except ValueError:
            continue
        if publication is None:
            continue
        yield {
            "publication": publication,
            "producer_event_id": item.get("producer_event_id"),
            "occurred_at": item.get("occurred_at"),
            "source": copy.deepcopy(item.get("source")),
        }
    workload = producer.get("workload")
    artifacts = workload.get("latest_artifacts") if isinstance(workload, dict) else None
    for item in reversed(artifacts if isinstance(artifacts, list) else []):
        if not isinstance(item, dict):
            continue
        try:
            publication = artifact_publication(item)
        except ValueError:
            continue
        if publication is not None:
            yield {
                "publication": publication,
                "producer_event_id": item.get("event_id"),
                "occurred_at": item.get("occurred_at"),
                "source": copy.deepcopy(item.get("source")),
            }


def _satisfy_from_current_artifacts(
    job: dict[str, Any], workflow_jobs: Iterable[dict[str, Any]]
) -> None:
    """Resolve a newly admitted wait from any valid producer attempt."""

    workflow_jobs = list(workflow_jobs)
    project_id = job_project(job)
    workflow_id = str(job.get("workflow_id") or "")
    for task_id, artifact_id in artifact_conditions(job):
        for producer in _artifact_attempts(workflow_jobs, project_id, workflow_id, task_id):
            for item in _artifact_evidence(producer):
                publication = item["publication"]
                if publication.get("artifact_id") != artifact_id:
                    continue
                producer_event_id = item.get("producer_event_id")
                occurred_at = item.get("occurred_at")
                if not isinstance(producer_event_id, str) or not isinstance(occurred_at, str):
                    continue
                _remember_condition(
                    job,
                    _condition_evidence(
                        producer=producer,
                        publication=publication,
                        producer_event_id=producer_event_id,
                        occurred_at=occurred_at,
                    ),
                )
                break
            else:
                continue
            break


def _satisfy_artifact_waiters(
    controller: Controller,
    producer: dict[str, Any],
    event: dict[str, Any],
    queue_event_id: str,
) -> None:
    """Apply one typed publication only to explicitly waiting workflow jobs."""

    publication = artifact_publication(event["data"])
    workflow_id = producer.get("workflow_id")
    task_id = producer.get("task_id")
    if publication is None or not isinstance(workflow_id, str) or not isinstance(task_id, str):
        return
    project_id = job_project(producer)
    if (
        producer.get("workflow_invalid")
        or producer.get("workflow_id") != workflow_id
        or producer.get("task_id") != task_id
        or job_project(producer) != project_id
    ):
        return
    for job in controller.state["jobs"].values():
        if (
            job.get("state") != "blocked"
            or job.get("workflow_invalid")
            or job_project(job) != project_id
            or job.get("workflow_id") != workflow_id
            or (task_id, publication["artifact_id"]) not in artifact_conditions(job)
        ):
            continue
        evidence = _condition_evidence(
            producer=producer,
            publication=publication,
            producer_event_id=event["event_id"],
            occurred_at=event["occurred_at"],
            queue_event_id=queue_event_id,
        )
        if _remember_condition(job, evidence):
            emit(
                controller,
                "condition.satisfied",
                job=job,
                data=evidence,
                durable=False,
                snapshot=False,
            )


def _record_evacuation_checkpoint(
    controller: Controller,
    job: dict[str, Any],
    event: dict[str, Any],
    publication: dict[str, Any] | None,
) -> None:
    """Record a strict checkpoint observed after an evacuation request."""

    if publication is None or event.get("data", {}).get("artifact_type") != "checkpoint":
        return
    evacuation = controller.state.get("evacuation")
    if not isinstance(evacuation, dict):
        return
    target = evacuation.get("targets", {}).get(job.get("id"))
    requested_at = target.get("requested_at") if isinstance(target, dict) else None
    if not isinstance(target, dict) or not isinstance(requested_at, str):
        return
    try:
        after_request = datetime.fromisoformat(event["occurred_at"]) >= datetime.fromisoformat(
            requested_at
        )
    except (KeyError, TypeError, ValueError):
        return
    if not after_request or target.get("outcome") not in {"waiting", "checkpointed"}:
        return
    target["outcome"] = "checkpointed"
    target["checkpoint_event_id"] = event["event_id"]
    target["checkpoint_publication"] = copy.deepcopy(publication)
    request = controller.state.get("evacuation_requests", {}).get(evacuation.get("request_id"))
    if isinstance(request, dict):
        _evacuation_emit(controller, evacuation, request, "evacuation.checkpointed")


def _has_artifact_wait_reference(
    controller: Controller, producer: dict[str, Any], artifact_id: str
) -> bool:
    """Check hot and cold workflow declarations before retaining exact evidence."""

    project_id = job_project(producer)
    workflow_id = producer.get("workflow_id")
    task_id = producer.get("task_id")
    if not isinstance(workflow_id, str) or not isinstance(task_id, str):
        return False
    evacuation = controller.state.get("evacuation")
    request = (
        controller.state.get("evacuation_requests", {}).get(evacuation.get("request_id"))
        if isinstance(evacuation, dict) and evacuation.get("state") == "armed"
        else None
    )
    trigger = request.get("trigger") if isinstance(request, dict) else None
    scope = request.get("scope") if isinstance(request, dict) else None
    if (
        isinstance(trigger, dict)
        and isinstance(scope, dict)
        and scope.get("project_id") == project_id
        and scope.get("workflow_id") == workflow_id
        and trigger.get("task_id") == task_id
        and trigger.get("artifact_id") == artifact_id
    ):
        return True
    candidates: list[dict[str, Any]] = list(controller.state["jobs"].values())
    archived = _archived_workflow_jobs(controller, project_id, workflow_id)
    if archived:
        candidates.extend(archived)
    for candidate in candidates:
        if (
            candidate.get("id") == producer.get("id")
            or candidate.get("workflow_invalid")
            or candidate.get("workflow_id") != workflow_id
        ):
            continue
        try:
            matches = job_project(candidate) == project_id and (
                task_id,
                artifact_id,
            ) in artifact_conditions(candidate)
        except (TypeError, ValueError):
            matches = False
        if matches:
            return True
    return False


def _retain_exact_artifact_evidence(
    controller: Controller,
    producer: dict[str, Any],
    event: dict[str, Any],
    publication: dict[str, Any],
) -> None:
    """Retain publications referenced by declared workflow conditions."""

    if not _has_artifact_wait_reference(controller, producer, publication["artifact_id"]):
        return
    publication_digest = _publication_digest(publication)
    evidence = list(producer.get("artifact_condition_evidence") or [])
    for item in evidence:
        item_publication = item.get("publication") if isinstance(item, dict) else None
        if not isinstance(item_publication, dict) or item_publication.get("artifact_id") != publication["artifact_id"]:
            continue
        existing_digest = item.get("publication_sha256") or _publication_digest(
            item_publication
        )
        if existing_digest != publication_digest:
            raise StorageError(
                f"conflicting publications for artifact {publication['artifact_id']}"
            )
        return
    evidence.append(
        {
            "publication": copy.deepcopy(publication),
            "publication_sha256": publication_digest,
            "producer_event_id": event["event_id"],
            "occurred_at": event["occurred_at"],
            "source": copy.deepcopy(event.get("source", {})),
        }
    )
    producer["artifact_condition_evidence"] = evidence


def _publication_digest(publication: dict[str, Any]) -> str:
    """Hash one normalized publication independent of report event identity."""

    payload = json.dumps(
        publication, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _check_artifact_condition_conflict(
    producer: dict[str, Any], publication: dict[str, Any]
) -> None:
    """Reject a conflicting immutable publication before state mutation."""

    digest = _publication_digest(publication)
    for item in list(producer.get("artifact_condition_evidence") or []):
        if not isinstance(item, dict):
            continue
        existing = item.get("publication")
        if not isinstance(existing, dict) or existing.get("artifact_id") != publication["artifact_id"]:
            continue
        existing_digest = item.get("publication_sha256") or _publication_digest(existing)
        if existing_digest != digest:
            raise StorageError(
                f"conflicting publications for artifact {publication['artifact_id']}"
            )


def _report_capability_valid(
    job: dict[str, Any], event: dict[str, Any], legacy_projects: tuple[str, ...] = (),
) -> bool:
    """Permit old unsigned clients only in explicitly operator-opted-in projects."""

    expected = job.get("launch_token")
    supplied = event.get("source", {}).get("launch_token")
    if supplied is None and job_project(job) in legacy_projects:
        return True
    return not isinstance(expected, str) or supplied == expected


def _initial_job_event(
    controller: Controller,
    job: dict[str, Any],
    prospective: dict[str, dict[str, Any]],
) -> str:
    """Resolve one staged job's initial state without publishing it."""

    if job.get("state") == "rejected":
        return "job.rejected"
    request = ResourceRequest.from_dict(job["request"])
    # A targeted retry was validated before evacuation. If its lease is no
    # longer available, admit the retry but leave placement to the scheduler.
    fit_error = (
        None if "retry_lease_id" in job else _request_fit_error(controller, request, job_project(job))
    )
    if fit_error is not None:
        job["state"] = "rejected"
        job["finished_at"] = utc_now()
        job["reason"], job["error"] = fit_error
        return "job.rejected"
    if job.get("workflow_id") is None:
        return "job.queued"

    all_workflow_jobs = [
        candidate
        for candidate in prospective.values()
        if (
            job_project(candidate) == job_project(job)
            and candidate.get("workflow_id") == job["workflow_id"]
        )
    ]
    _satisfy_from_current_artifacts(job, all_workflow_jobs)
    workflow_jobs = _resolution_workflow_jobs(
        all_workflow_jobs, job_project(job), job["workflow_id"]
    )
    resolution = resolve_dependencies(job, workflow_jobs)
    job["blockers"] = resolution["blockers"]
    if resolution["decision"] == "ready":
        job["dependency_gate_passed"] = True
        job["resolved_dependencies"] = _resolved_dependency_ids(job, workflow_jobs)
        job["resolved_conditions"] = _resolved_condition_evidence(job)
        return "job.queued"
    elif resolution["decision"] == "blocked":
        job["dependency_gate_passed"] = False
        job["state"] = "blocked"
        job["reason"] = "waiting_for_dependencies"
        return "job.blocked"
    else:
        job["dependency_gate_passed"] = True
        job["state"] = "skipped"
        job["finished_at"] = utc_now()
        job["reason"] = "dependency_unsatisfied"
        return "job.skipped"


def _admit_job(
    controller: Controller,
    job: dict[str, Any],
    prospective: dict[str, dict[str, Any]],
) -> None:
    """Publish one staged job's first authoritative lifecycle state."""

    event_kind = _initial_job_event(controller, job, prospective)
    # Invalid legacy inbox items can contain only part of a job spec.  Write
    # request provenance only after the fields it promises have been validated.
    if all(key in job for key in ("argv", "cwd", "env", "request")):
        write_request_record(controller.root, job)
    if job.get("state") in TERMINAL_JOB_STATES:
        record_terminal_result(controller, job)
        event_kind = f"job.{job['state']}"
    controller.state["jobs"][job["id"]] = job
    emit(controller, event_kind, job=job)


def _stage_request(
    request_id: str,
    spec: dict[str, Any] | None,
    queue_order: int,
    prospective: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    """Stage one directory-keyed request and flag unusable identities."""

    if spec is None:
        return (
            _rejected_job({}, queue_order, request_id, ValueError("unreadable request spec")),
            True,
        )
    if spec.get("job_id") != request_id:
        return (
            _rejected_job(
                spec,
                queue_order,
                request_id,
                ValueError("job_id does not match request directory"),
            ),
            True,
        )
    return _stage_job(spec, queue_order, prospective), False


def _finish_staged_request(
    controller: Controller, job: dict[str, Any], malformed_identity: bool
) -> None:
    """Retire one admitted inbox entry without endangering the serve loop."""

    try:
        if malformed_identity:
            reject_request(controller.root, job["id"])
        else:
            accept_request(
                controller.root,
                job["id"],
                identity_digest=job["request_digest"],
            )
    except (OSError, StorageError) as exc:
        # Admission is already durable. Retain the request directory for
        # diagnosis or exact retry and let unrelated jobs continue.
        _storage_notice(controller, "finish_request", job["id"], exc)


def _atomic_specs(submission_id: str, document: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate an envelope's outer identity before staging any task."""

    if document.get("submission_id") != submission_id:
        raise ValueError("submission_id does not match request directory")
    if document.get("kind") != "workflow":
        raise ValueError("atomic submission kind must be 'workflow'")
    expected_digest = document.get("identity_sha256")
    if not isinstance(expected_digest, str) or expected_digest != submission_identity_digest(
        document
    ):
        raise ValueError("submission identity digest does not match its content")
    specs = document.get("jobs")
    if not isinstance(specs, list) or not specs or len(specs) > 256:
        raise ValueError("submission jobs must contain between 1 and 256 tasks")
    if not all(isinstance(spec, dict) for spec in specs):
        raise ValueError("submission jobs must contain JSON objects")
    project_id = normalize_project_id(document.get("project_id"))
    workflow_id = document.get("workflow_id")
    if not isinstance(workflow_id, str) or not workflow_id.strip():
        raise ValueError("submission workflow_id must be a non-empty string")
    job_ids = [spec.get("job_id") for spec in specs]
    if not all(isinstance(job_id, str) and job_id for job_id in job_ids):
        raise ValueError("every submitted task must have a job_id")
    if len(set(job_ids)) != len(job_ids):
        raise ValueError("submission contains duplicate job IDs")
    for spec in specs:
        if normalize_project_id(spec.get("project_id")) != project_id:
            raise ValueError("every task must use the submission project")
        if spec.get("workflow_id") != workflow_id:
            raise ValueError("every task must use the submission workflow_id")
    return specs


def _stage_atomic_submission(
    controller: Controller,
    submission_id: str,
    document: dict[str, Any],
    next_order: int,
    prospective: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Stage a whole DAG or raise without changing authoritative state."""

    specs = _atomic_specs(submission_id, document)
    staged: list[dict[str, Any]] = []
    candidate_state = dict(prospective)
    project_id = normalize_project_id(document.get("project_id"))
    workflow_id = str(document["workflow_id"])
    archived = _archived_workflow_jobs(controller, project_id, workflow_id)
    if archived is None:
        raise TransientStorageError(
            f"workflow history unavailable for {project_id}/{workflow_id}"
        )
    candidate_state = {
        **{job["id"]: job for job in archived},
        **candidate_state,
    }
    for offset, spec in enumerate(specs, start=1):
        job_id = str(spec["job_id"])
        if (
            job_id in candidate_state
            or find_archived_job(controller.root, job_id)
            or request_receipt_digest(controller.root, job_id) is not None
        ):
            raise WorkflowError(f"job ID {job_id!r} was already admitted")
        job = _stage_job(spec, next_order + offset, candidate_state)
        if job.get("state") == "rejected":
            raise WorkflowError(str(job.get("error") or "invalid workflow task"))
        staged.append(job)
        candidate_state[job_id] = job

    workflow_jobs = _resolution_workflow_jobs(candidate_state.values(), project_id, workflow_id)
    validate_workflows(workflow_jobs)
    unknown = {
        str(job["task_id"]): names
        for job in staged
        if (
            names := _unknown_constraint_nodes(
                controller, ResourceRequest.from_dict(job["request"])
            )
        )
    }
    if unknown:
        raise ValueError(f"tasks name nodes outside this allocation: {unknown!r}")
    impossible = [
        str(job["task_id"])
        for job in staged
        if not _capacity_can_ever_fit(
            controller, ResourceRequest.from_dict(job["request"]), project_id
        )
    ]
    if impossible:
        raise ValueError(f"tasks cannot fit this allocation: {impossible!r}")
    return staged


def _finish_atomic_submission(
    controller: Controller, submission_id: str, document: dict[str, Any]
) -> None:
    try:
        specs = document.get("jobs")
        if isinstance(specs, list):
            for spec in specs:
                if isinstance(spec, dict) and isinstance(spec.get("job_id"), str):
                    record_request_receipt(
                        controller.root,
                        spec["job_id"],
                        job_identity_digest(spec),
                    )
        accept_submission(
            controller.root,
            submission_id,
            identity_digest=submission_identity_digest(document),
        )
    except (OSError, StorageError) as exc:
        _storage_notice(controller, "finish_submission", submission_id, exc)


def _admit_atomic_submission(
    controller: Controller,
    submission_id: str,
    document: dict[str, Any],
    next_order: int,
    prospective: dict[str, dict[str, Any]],
) -> int:
    """Commit all initial task images in one record, or commit none of them."""

    try:
        jobs = _stage_atomic_submission(
            controller, submission_id, document, next_order, prospective
        )
    except TransientStorageError:
        return next_order
    except (KeyError, StorageError, TypeError, ValueError) as exc:
        emit(
            controller,
            "submission.rejected",
            data={
                "submission_id": submission_id,
                "project_id": document.get("project_id"),
                "workflow_id": document.get("workflow_id"),
                "reason": str(exc),
            },
        )
        # Retire the envelope (and burn its IDs) only once the rejection,
        # the only record of why, is durable.
        after_commit(
            controller,
            lambda: _finish_atomic_submission(controller, submission_id, document),
        )
        return next_order

    complete = {**prospective, **{job["id"]: job for job in jobs}}
    events = [_initial_job_event(controller, job, complete) for job in jobs]
    for index, job in enumerate(jobs):
        write_request_record(controller.root, job)
        if job.get("state") in TERMINAL_JOB_STATES:
            record_terminal_result(controller, job)
            events[index] = f"job.{job['state']}"
    controller.state["jobs"].update({job["id"]: job for job in jobs})
    controller.state["next_queue_order"] = next_order + len(jobs)
    emit_submission(controller, submission_id, jobs)
    for job, event_kind in zip(jobs, events, strict=True):
        emit(
            controller,
            event_kind,
            job_id=job["id"],
            data={"submission_id": submission_id},
            durable=False,
            snapshot=False,
        )
    commit_snapshot(controller)
    _finish_atomic_submission(controller, submission_id, document)
    return next_order + len(jobs)


def _ingest_requests(controller: Controller) -> None:
    """Admit pending requests with one commit, then retire their inbox files."""

    with group_commit(controller):
        _admit_pending_requests(controller)


def _admit_pending_requests(controller: Controller) -> None:
    known = controller.state["jobs"]
    next_order = max(
        int(controller.state.get("next_queue_order", 0)),
        max(
            (int(job.get("queue_order", 0)) for job in known.values()),
            default=0,
        ),
    )
    # Directory timestamps are not a safe admission signal on every shared
    # filesystem. Listing names each poll is cheap; only unknown specs are read.
    submissions = list_submissions(controller.root)
    requests = list_requests(controller.root, exclude=known.keys())
    # Keep every new request outside public state until its admission event.
    # Otherwise an earlier emit could snapshot a later task before its
    # dependency decision, and a crash could make that task runnable.
    staged: list[tuple[dict[str, Any], bool]] = []
    prospective: dict[str, dict[str, Any]] = {}
    workflow_keys: set[tuple[str, str]] = set()
    for _, spec in requests:
        if spec is None or not isinstance(spec.get("workflow_id"), str):
            continue
        try:
            workflow_keys.add((job_project(spec), str(spec["workflow_id"])))
        except ValueError:
            continue
    deferred_workflows: set[tuple[str, str]] = set()
    for project_id, workflow_id in workflow_keys:
        archived = _archived_workflow_jobs(controller, project_id, workflow_id)
        if archived is None:
            deferred_workflows.add((project_id, workflow_id))
            continue
        prospective.update({job["id"]: job for job in archived})
    prospective.update(known)
    atomic_job_ids: set[str] = set()
    for submission_id, document, atomic in submissions:
        if not atomic:
            continue
        if document is None:
            # Decodable corruption is a permanent verdict; transient reads do
            # not appear in list_submissions and are retried next tick. The
            # envelope is retired only after its rejection is durable.
            emit(
                controller,
                "submission.rejected",
                data={"submission_id": submission_id, "reason": "invalid document"},
            )

            def reject_envelope(submission_id: str = submission_id) -> None:
                try:
                    reject_request(controller.root, submission_id)
                except (OSError, StorageError) as exc:
                    _storage_notice(controller, "reject_submission", submission_id, exc)

            after_commit(controller, reject_envelope)
            continue
        specs = document.get("jobs")
        job_ids = (
            {
                str(spec.get("job_id"))
                for spec in specs
                if isinstance(specs, list) and isinstance(spec, dict)
            }
            if isinstance(specs, list)
            else set()
        )
        atomic_job_ids.update(job_ids)
        if job_ids and job_ids <= set(known):
            _finish_atomic_submission(controller, submission_id, document)
            continue
        next_order = _admit_atomic_submission(
            controller, submission_id, document, next_order, prospective
        )
        prospective.update(known)

    for request_id, spec in requests:
        # Atomic specs were handled as one transaction above.
        if request_id in atomic_job_ids:
            continue
        if request_id in prospective:
            continue
        if spec is not None and isinstance(spec.get("workflow_id"), str):
            try:
                workflow_key = (job_project(spec), str(spec["workflow_id"]))
            except ValueError:
                workflow_key = None
            if workflow_key in deferred_workflows:
                continue
        next_order += 1
        job, malformed_identity = _stage_request(request_id, spec, next_order, prospective)
        staged.append((job, malformed_identity))
        prospective[request_id] = job

    controller.state["next_queue_order"] = next_order
    for job, malformed_identity in staged:
        _admit_job(controller, job, prospective)
    if staged:
        # A request directory is the only full copy of its job until the
        # admission event is durable; retire inbox entries only afterwards.
        def finish_staged() -> None:
            for job, malformed_identity in staged:
                _finish_staged_request(controller, job, malformed_identity)

        after_commit(controller, finish_staged)


def _workflow_groups(
    jobs: dict[str, dict[str, Any]],
) -> tuple[
    dict[tuple[str, str], list[dict[str, Any]]],
    dict[tuple[str, str], list[dict[str, Any]]],
    dict[tuple[str, str], tuple[tuple[str, object], ...]],
]:
    """Group jobs and cheap change signatures in one allocation-wide scan."""

    workflows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    blocked: dict[tuple[str, str], list[dict[str, Any]]] = {}
    signatures: dict[tuple[str, str], list[tuple[str, object]]] = {}
    for job in jobs.values():
        workflow_id = job.get("workflow_id")
        task_id = job.get("task_id")
        if not isinstance(workflow_id, str) or not isinstance(task_id, str):
            continue
        workflow_key = (job_project(job), workflow_id)
        condition_signature = tuple(
            sorted(
                (
                    str(item.get("task_id")),
                    str(item.get("artifact_id")),
                    str((item.get("publication") or {}).get("sha256")),
                )
                for item in job.get("condition_satisfactions") or []
                if isinstance(item, dict)
            )
        )
        signatures.setdefault(workflow_key, []).append(
            (job["id"], (job.get("state"), condition_signature))
        )
        workflows.setdefault(workflow_key, []).append(job)
        if job.get("state") == "blocked" and not job.get("workflow_invalid"):
            blocked.setdefault(workflow_key, []).append(job)
    return (
        workflows,
        blocked,
        {workflow_key: tuple(items) for workflow_key, items in signatures.items()},
    )


def _refresh_dependencies(controller: Controller) -> None:
    """Refresh dirty workflows, including terminal dependency cascades."""

    with group_commit(controller):
        _refresh_dirty_workflows(controller)


def _retry_pending(controller: Controller, producer: dict[str, Any]) -> bool:
    """Return whether a terminal attempt still expects a deterministic retry."""

    if producer.get("successor_job_id") is not None:
        return False
    reason = producer.get("reason")
    if not isinstance(reason, str) or _recovery_candidate(producer) is None:
        return False
    if reason in AUTO_RECOVERY_REASONS:
        # Admitted by the next controller start in this or a later allocation.
        return True
    evacuation = controller.state.get("evacuation")
    return (
        reason == "evacuated"
        and isinstance(evacuation, dict)
        and evacuation.get("state") not in {"complete", "partial", "cancelled"}
        and producer.get("id") in (evacuation.get("targets") or {})
    )


def _final_artifact_producers(
    controller: Controller,
    resolution_jobs: list[dict[str, Any]],
    blocked_jobs: list[dict[str, Any]],
    now: float,
) -> tuple[set[str], float | None]:
    """Find terminal producers whose awaited publications can no longer arrive.

    A producer that never ran (skipped or rejected) is final at once. Any
    other terminal producer is final only when no deterministic retry is due,
    its report inbox is empty, and ``ARTIFACT_SKIP_GRACE_SECONDS`` have passed
    since it finished, which covers a publication spooled just before exit
    that the shared filesystem has not shown the controller yet. Also return
    the earliest wall-clock time at which a pending producer should be
    re-examined.
    """

    selected = select_task_attempts(resolution_jobs)
    final: set[str] = set()
    recheck_at: float | None = None
    examined: set[str] = set()
    for job in blocked_jobs:
        satisfied = {
            (item.get("task_id"), item.get("artifact_id"))
            for item in job.get("condition_satisfactions") or []
            if isinstance(item, dict)
        }
        for task_id, artifact_id in artifact_conditions(job):
            if (task_id, artifact_id) in satisfied:
                continue
            producer = selected.get((job_project(job), str(job["workflow_id"]), task_id))
            producer_id = producer.get("id") if producer is not None else None
            if (
                producer is None
                or not isinstance(producer_id, str)
                or producer_id in examined
                or producer.get("state") not in TERMINAL_JOB_STATES
            ):
                continue
            examined.add(producer_id)
            if producer.get("state") in {"skipped", "rejected"}:
                final.add(producer_id)
                continue
            if _retry_pending(controller, producer):
                continue
            finished = _wall_time(producer.get("finished_at") or producer.get("submitted_at"))
            if finished is None:
                # Without a trustworthy end time the settling time cannot be
                # proven; keep waiting (an operator can cancel explicitly).
                continue
            settles_at = finished + ARTIFACT_SKIP_GRACE_SECONDS
            if settles_at > now:
                recheck_at = settles_at if recheck_at is None else min(recheck_at, settles_at)
                continue
            if report_inbox_pending(controller.root, producer_id):
                retry = now + REPORT_INBOX_RECHECK_SECONDS
                recheck_at = retry if recheck_at is None else min(recheck_at, retry)
                continue
            final.add(producer_id)
    return final, recheck_at


def _wall_time(value: object) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _refresh_dirty_workflows(controller: Controller) -> None:
    jobs = controller.state["jobs"]
    workflows, blocked_by_workflow, signatures = _workflow_groups(jobs)
    previous = controller.workflow_signatures
    now = time.time()
    recheck = controller.workflow_recheck_at
    for workflow_key in [key for key in recheck if key not in signatures]:
        del recheck[workflow_key]
    dirty = (
        list(signatures)
        if previous is None
        else [
            workflow_key
            for workflow_key, signature in signatures.items()
            if previous.get(workflow_key) != signature
            or recheck.get(workflow_key, now + 1) <= now
        ]
    )
    if not dirty:
        controller.workflow_signatures = signatures
        return

    uncached: set[tuple[str, str]] = set()
    # Each skip writes an immutable result record; bound one tick's work so a
    # backlog of thousands of stale waits drains over several short ticks.
    budget = MAX_DEPENDENCY_SKIPS_PER_TICK
    for index, workflow_key in enumerate(dirty):
        if budget <= 0:
            uncached.update(dirty[index:])
            break
        recheck.pop(workflow_key, None)
        project_id, workflow_id = workflow_key
        blocked_jobs = blocked_by_workflow.get(workflow_key, [])
        if not blocked_jobs:
            continue
        archived = _archived_workflow_jobs(controller, project_id, workflow_id)
        if archived is None:
            uncached.add(workflow_key)
            continue
        try:
            resolution_jobs = _resolution_workflow_jobs(
                [
                    *archived,
                    *workflows[workflow_key],
                ],
                project_id,
                workflow_id,
            )
            final_producers, recheck_at = _final_artifact_producers(
                controller, resolution_jobs, blocked_jobs, now
            )
            resolutions = resolve_blocked_jobs(
                resolution_jobs, final_producers=final_producers
            )
        except WorkflowError as exc:
            # Repair invalid persisted graphs one task at a time. Leaving the
            # cache dirty retries the remaining graph on the next tick.
            job = blocked_jobs[0]
            _mark_workflow_rejected(job, exc)
            record_terminal_result(controller, job)
            emit(controller, f"job.{job['state']}", job=job)
            uncached.add(workflow_key)
            continue
        if recheck_at is not None:
            recheck[workflow_key] = recheck_at

        jobs_by_key = {(project_id, workflow_id, job["task_id"]): job for job in blocked_jobs}
        # The batch resolver returns topological order, so predicted upstream
        # queued/skipped states become real before dependent events are emitted.
        for key, resolution in resolutions.items():
            job = jobs_by_key[key]
            blockers = resolution["blockers"]
            decision = resolution["decision"]
            if decision == "skipped" and budget <= 0:
                # Later resolutions may assume this skip; stop the workflow
                # here and finish it next tick.
                uncached.add(workflow_key)
                break
            if decision == "ready":
                job["dependency_gate_passed"] = True
                job["state"] = "queued"
                job["reason"] = None
                job["blockers"] = []
                job["resolved_dependencies"] = _resolved_dependency_ids(job, resolution_jobs)
                job["resolved_conditions"] = _resolved_condition_evidence(job)
                handoff = _slot_handoff(job, jobs)
                if handoff is not None:
                    job["handoff"] = handoff
                emit(controller, "job.queued", job=job)
            elif decision == "skipped":
                budget -= 1
                job["dependency_gate_passed"] = True
                job["state"] = "skipped"
                job["finished_at"] = utc_now()
                job["reason"] = resolution["reason"]
                job["blockers"] = blockers
                record_terminal_result(controller, job)
                emit(controller, f"job.{job['state']}", job=job)
            elif blockers != job.get("blockers"):
                job["blockers"] = blockers

    # Cache each workflow independently: an unrelated job transition must not
    # revalidate every blocked graph in the allocation.
    _, _, current = _workflow_groups(jobs)
    controller.workflow_signatures = {
        workflow_key: signature
        for workflow_key, signature in current.items()
        if workflow_key not in uncached
    }


def _finish_missing_cancel(controller: Controller, command: dict[str, Any], job_id: str) -> bool:
    """Emit an archived/unknown outcome; return false when it should retry."""

    if request_pending(controller.root, job_id):
        return False
    try:
        archived = find_archived_job(controller.root, job_id)
    except TransientStorageError as exc:
        _storage_notice(controller, "read_archived_job", job_id, exc)
        return False
    except (OSError, StorageError) as exc:
        _storage_notice(controller, "read_archived_job", job_id, exc)
        archived = None

    data = {"request_id": command.get("request_id"), "job_id": job_id}
    if archived is None:
        emit(
            controller,
            "command.rejected",
            data={**data, "reason": "unknown_job"},
        )
    else:
        emit(
            controller,
            "job.cancel_ignored",
            data={**data, "reason": f"job_is_{archived.get('state', 'terminal')}"},
        )
    return True


def _ingest_commands(
    controller: Controller,
    limit: int = MAX_COMMANDS_PER_TICK,
    bulk_limit: int = MAX_BULK_CANCELS_PER_TICK,
) -> None:
    """Apply a bounded batch of commands and persist their effects once.

    Every command's transitions are emitted inside one group commit. A command
    file is acknowledged (immutable receipt, then removal) only after the
    journal and snapshot containing its effect are durable, so a crash at any
    point either replays the outcome from the journal or retries the command.
    """

    handled: list[tuple[Path, dict[str, Any], dict[str, Any] | None]] = []
    stops: list[RunningProcess] = []
    bulk_budget = bulk_limit
    with group_commit(controller):
        for source in command_sources(controller.root)[:limit]:
            command = read_json(source)
            if command.get("kind") == "cancel_jobs":
                finished, outcome, used = _apply_bulk_cancel(
                    controller, command, stops, bulk_budget
                )
                bulk_budget -= used
                if finished:
                    handled.append((source, command, outcome))
            elif command.get("kind") == "lease.attach":
                handled.append((source, command, attach_lease(controller, command)))
            elif command.get("kind") == "lease.release":
                handled.append((source, command, release_lease(controller, command)))
            elif command.get("kind") == "lease.pools":
                handled.append((source, command, change_pools(controller, command)))
            elif command.get("kind") == "hold.placement":
                handled.append((source, command, change_hold_drain(controller, command)))
            elif command.get("kind") in {"evacuate", "evacuate_to_hold", "evacuate_hold", "lease.swap"}:
                try:
                    _begin_evacuation(controller, command)
                    outcome = (
                        {"state": "accepted"} if command["kind"] != "evacuate" else None
                    )
                except (KeyError, StorageError, TypeError, ValueError) as exc:
                    outcome = {"state": "rejected", "reason": str(exc)}
                    emit(
                        controller,
                        "command.rejected",
                        data={"request_id": command.get("request_id"), "reason": outcome["reason"]},
                    )
                handled.append((source, command, outcome))
            elif _apply_command(controller, command, stops):
                handled.append((source, command, None))
        if stops:
            # Cancelling transitions are durable before any launcher sees them.
            ensure_committed(controller)
            for running in stops:
                stop_launcher(controller, running)
        if handled:
            after_commit(
                controller, lambda: acknowledge_commands(controller.root, handled)
            )


def _bulk_project(selector: dict[str, Any]) -> dict[str, str]:
    """Scope an operation's events to its project for filtered observers."""

    project_id = selector.get("project_id")
    return {"project_id": project_id} if isinstance(project_id, str) else {}


def _start_bulk_cancel(
    controller: Controller, command: dict[str, Any]
) -> dict[str, Any] | None:
    """Resolve a new bulk cancellation into a fixed, ordered target list.

    Return None to retry next tick while a named job still awaits admission
    or an archived lookup hits a transient storage error.
    """

    request_id = command.get("request_id")
    if (
        not isinstance(request_id, str)
        or not request_id
        or "/" in request_id
        or len(request_id) > 200
    ):
        raise ValueError("bulk cancellation request_id must be a path-safe string")
    selector = cancel_selector(command.get("selector"))
    jobs = controller.state["jobs"]
    archived_terminal = 0
    unknown: list[str] = []
    unscoped = {key: value for key, value in selector.items() if key != "states"}
    missing = [job_id for job_id in selector.get("job_ids") or () if job_id not in jobs]
    if missing:
        pending = {job_id for job_id, _ in list_requests(controller.root)}
        if pending.intersection(missing):
            return None
        for job_id in missing:
            try:
                archived = find_archived_job(controller.root, job_id)
            except (OSError, TransientStorageError) as exc:
                # The outcome is immutable; never record a read failure as
                # an unknown job. Report it and retry the command next tick.
                _storage_notice(controller, "read_archived_job", job_id, exc)
                return None
            except StorageError as exc:
                _storage_notice(controller, "read_archived_job", job_id, exc)
                archived = None
            if archived is not None and selector_matches(archived, unscoped):
                archived_terminal += 1
            else:
                unknown.append(job_id)
    # Jobs this request already cancelled before a crash lost the operation
    # record (but not its journaled cancellations) still count as cancelled.
    targets = sorted(
        (
            job
            for job in jobs.values()
            if not is_system_job(job)
            and (
                selector_matches(job, selector)
                or (
                    job.get("cancel_request_id") == request_id
                    and selector_matches(job, unscoped)
                )
            )
        ),
        key=lambda job: (int(job.get("queue_order", 0)), str(job["id"])),
    )
    operation = {
        "v": 1,
        "kind": "cancel_jobs",
        "request_id": request_id,
        # Explicit IDs are resolved into targets; keep only the filters.
        "selector": selector_summary(selector),
        "started_at": utc_now(),
        "targets": [job["id"] for job in targets],
        "position": 0,
        "counts": {
            "matched": len(targets) + archived_terminal,
            "cancelled": 0,
            "cancelling": 0,
            "ignored": archived_terminal,
            "unknown": len(unknown),
        },
        "unknown_job_ids": unknown[:MAX_REPORTED_UNKNOWN_JOB_IDS],
    }
    controller.state.setdefault("bulk_operations", {})[request_id] = operation
    # The journaled operation (and later progress records) let recovery
    # rebuild it exactly even when the snapshot holding it is lost.
    emit(
        controller,
        "jobs.cancel_started",
        data={
            "request_id": request_id,
            "selector": operation["selector"],
            "counts": copy.deepcopy(operation["counts"]),
            "operation": copy.deepcopy(operation),
            **_bulk_project(selector),
        },
    )
    return operation


def _apply_bulk_cancel(
    controller: Controller,
    command: dict[str, Any],
    stops: list[RunningProcess],
    budget: int,
) -> tuple[bool, dict[str, Any] | None, int]:
    """Advance one bulk cancellation by at most ``budget`` jobs.

    Return whether the operation finished, its outcome, and the jobs used.
    The operation and its counts live in the snapshot between ticks. Each
    cancelled job records the operation's request ID, so a crash between a
    durable journal batch and its snapshot still counts that job once.
    """

    request_id = command.get("request_id")
    operations = controller.state.setdefault("bulk_operations", {})
    operation = operations.get(request_id) if isinstance(request_id, str) else None
    if operation is None:
        try:
            operation = _start_bulk_cancel(controller, command)
        except (TypeError, ValueError) as exc:
            emit(
                controller,
                "command.rejected",
                data={"request_id": request_id, "reason": str(exc)},
            )
            return True, {"state": "rejected", "reason": str(exc)}, 0
        if operation is None:
            return False, None, 0
    jobs = controller.state["jobs"]
    counts = operation["counts"]
    targets = operation["targets"]
    used = 0
    while operation["position"] < len(targets) and used < budget:
        job = jobs.get(targets[operation["position"]])
        operation["position"] += 1
        used += 1
        if job is None:
            # Archived since the operation started, therefore terminal.
            counts["ignored"] += 1
            continue
        replayed = job.get("cancel_request_id") == request_id
        if replayed or request_cancellation(
            controller, job, request_id, bulk=True, deferred_stops=stops
        ):
            bucket = job.get("state")
            counts[bucket if bucket in {"cancelled", "cancelling"} else "ignored"] += 1
        else:
            counts["ignored"] += 1
    if operation["position"] < len(targets):
        if used:
            emit(
                controller,
                "jobs.cancel_progress",
                data={
                    "request_id": request_id,
                    "position": operation["position"],
                    "counts": copy.deepcopy(counts),
                    **_bulk_project(operation["selector"]),
                },
            )
        return False, None, used
    del operations[request_id]
    # The receipt already holds the command and its selector.
    outcome = {
        "state": "completed",
        "request_id": request_id,
        "started_at": operation["started_at"],
        "completed_at": utc_now(),
        "counts": dict(counts),
        "unknown_job_ids": list(operation["unknown_job_ids"]),
    }
    emit(
        controller,
        "jobs.cancel_completed",
        data={
            **copy.deepcopy(outcome),
            "selector": operation["selector"],
            **_bulk_project(operation["selector"]),
        },
    )
    return True, outcome, used


def _apply_command(
    controller: Controller,
    command: dict[str, Any],
    stops: list[RunningProcess],
) -> bool:
    """Apply one command's transitions; return false to retry it next tick."""

    kind = command.get("kind")
    if kind == "cancel":
        job_id = str(command.get("job_id"))
        job = controller.state["jobs"].get(job_id)
        if job is None:
            # Submit returns only after its request is durable. If command
            # ingestion won a polling race, retain the cancel for next tick.
            return _finish_missing_cancel(controller, command, job_id)
        if is_system_job(job):
            emit(
                controller,
                "job.cancel_ignored",
                data={
                    "request_id": command.get("request_id"),
                    "job_id": job_id,
                    "reason": "system_job",
                },
            )
        elif not request_cancellation(
            controller,
            job,
            str(command.get("request_id") or ""),
            deferred_stops=stops,
        ):
            emit(
                controller,
                "job.cancel_ignored",
                data={
                    "request_id": command.get("request_id"),
                    "job_id": job_id,
                    "reason": f"job_is_{job['state']}",
                },
            )
    elif kind == "drain":
        data = {"request_id": command.get("request_id")}
        if controller.state["draining"]:
            emit(
                controller,
                "allocation.drain_ignored",
                data={**data, "reason": "already_draining"},
            )
        else:
            controller.state["draining"] = True
            controller.state["drain_requested"] = True
            controller.state["allocation"]["state"] = "draining"
            emit(controller, "allocation.draining", data=data)
    elif kind == "resume":
        data = {"request_id": command.get("request_id")}
        was_draining = bool(controller.state["draining"])
        if not was_draining and not controller.state.get("launches_paused", False):
            emit(
                controller,
                "allocation.resume_ignored",
                data={**data, "reason": "launches_not_paused"},
            )
        else:
            controller.state["draining"] = False
            controller.state["drain_requested"] = False
            controller.state["launches_paused"] = False
            controller.state["allocation"]["state"] = "running"
            emit(
                controller,
                "allocation.launches_resumed",
                data={**data, "cleared_drain": was_draining},
            )
    elif kind in {"evacuate_cancel", "evacuate-cancel"}:
        try:
            _evacuation_cancel(controller, command)
        except (StorageError, TypeError, ValueError) as exc:
            emit(
                controller,
                "command.rejected",
                data={
                    "request_id": command.get("request_id"),
                    "evacuation_request_id": command.get("evacuation_request_id"),
                    "reason": str(exc),
                },
            )
    elif kind in {"gpu.quarantine", "gpu.clear", "gpu.reprobe"}:
        request_id = command.get("request_id")
        try:
            node = str(command.get("node") or "")
            uuid = str(command.get("uuid") or "")
            at = utc_now()
            if kind == "gpu.reprobe":
                transition = reprobe_quarantine(
                    controller.state["gpu_health"],
                    node=node,
                    uuid=uuid,
                    at=at,
                )
            else:
                # On Slurm with per-GPU isolation an operator quarantine is
                # enforced by a sentinel step holding the device (gpu_holds),
                # so it needs no monitor sample and withholds no other GPU.
                enforcement = (
                    "hold"
                    if kind == "gpu.quarantine" and hold_enforced(controller, node)
                    else None
                )
                transition = set_quarantine(
                    controller.state["gpu_health"],
                    node=node,
                    uuid=uuid,
                    quarantined=kind == "gpu.quarantine",
                    at=at,
                    reason=(
                        str(command["reason"])
                        if isinstance(command.get("reason"), str)
                        else None
                    ),
                    enforcement=enforcement,
                )
                if enforcement is not None:
                    arm_gpu_hold(controller, node, transition["uuid"], at=at)
                else:
                    release_gpu_hold(controller, node, transition["uuid"])
        except HealthError as exc:
            emit(
                controller,
                "command.rejected",
                data={"request_id": request_id, "reason": str(exc)},
            )
        else:
            _emit_gpu_health(controller, [transition], request_id=request_id)
    else:
        emit(
            controller,
            "command.rejected",
            data={
                "request_id": command.get("request_id"),
                "reason": f"unknown_command:{kind}",
            },
        )
    return True


def _discard_journaled_reports(controller: Controller) -> None:
    """Acknowledge pending files whose batch outcomes survived a crash.

    New report outcomes carry a tiny acknowledgement map in the committed
    snapshot. The journal scan below is only a compatibility path for an
    interrupted controller from before that map existed.
    """

    listed = list_reports(controller.root)
    pending = {_report_id(source): (source, document) for source, document in listed}
    acknowledged: dict[Path, str | None] = {}
    report_acks = controller.state.setdefault("report_acks", {})
    legacy_format = controller.state.get("report_ack_v") != 1
    changed_snapshot = bool(report_acks) or legacy_format
    for report_id, digest in list(report_acks.items()):
        item = pending.pop(report_id, None)
        if item is not None:
            source, _ = item
            acknowledged[source] = digest if isinstance(digest, str) else None
        report_acks.pop(report_id, None)
    if acknowledged:
        accept_reports(
            tuple(acknowledged.items()),
            generation=int(controller.state.get("journal_generation", 0)),
        )
    if not pending or not legacy_format:
        controller.state["report_ack_v"] = 1
        if changed_snapshot:
            commit_snapshot(controller)
        return
    legacy = {
        (str(document.get("job_id")), str(document.get("event_id"))): source
        for source, document in pending.values()
        if isinstance(document, dict) and document.get("job_id") and document.get("event_id")
    }
    acknowledged = {}
    generation = int(controller.state.get("journal_generation", 0))
    for event in read_events(controller.root, generation=generation):
        key = (event.get("job_id"), event.get("source_event_id"))
        source = legacy.pop(key, None)
        if source is not None:
            _, document = pending.pop(_report_id(source))
            try:
                digest = report_identity_digest(validate_event(document))
            except (TypeError, ValueError):
                digest = None
            acknowledged[source] = digest
        if not pending:
            break
    accept_reports(
        tuple(acknowledged.items()),
        generation=int(controller.state.get("journal_generation", 0)),
    )
    controller.state["report_ack_v"] = 1
    if changed_snapshot:
        commit_snapshot(controller)


def _discard_journaled_commands(controller: Controller) -> None:
    """Acknowledge commands whose durable outcome survived a controller crash."""

    pending = {
        str(command.get("request_id")): (source, command)
        for source, command in list_commands(controller.root)
        if command.get("request_id")
    }
    if not pending:
        return
    generation = int(controller.state.get("journal_generation", 0))
    for event in read_events(controller.root, generation=generation):
        if event.get("kind") not in COMMAND_OUTCOME_KINDS:
            continue
        data = event.get("data")
        request_id = data.get("request_id") if isinstance(data, dict) else None
        if (
            event.get("kind") in {"evacuation.cancelled", "evacuation.cancel_replayed"}
            and isinstance(data, dict)
        ):
            request_id = data.get("cancel_request_id", request_id)
        if not isinstance(request_id, str) or not request_id:
            continue
        item = pending.pop(request_id, None)
        if item is not None:
            source, command = item
            if event.get("kind") == "jobs.cancel_completed":
                outcome = {
                    key: value
                    for key, value in data.items()
                    if key not in {"project_id", "selector"}
                }
            elif command.get("kind") == "cancel_jobs":
                outcome = {"state": "rejected", "reason": data.get("reason")}
            elif (
                command.get("kind") in {"evacuate", "evacuate_to_hold", "evacuate_hold", "lease.swap"}
                and event.get("kind") == "command.rejected"
            ):
                outcome = {"state": "rejected", "reason": data.get("reason")}
            elif command.get("kind") in {"evacuate_to_hold", "evacuate_hold", "lease.swap"}:
                outcome = {"state": "accepted"}
            elif command.get("kind") == "hold.placement":
                outcome = (
                    {"state": "rejected", "reason": data.get("reason")}
                    if event.get("kind") == "command.rejected"
                    else {"state": "drained" if data.get("draining") else "resumed"}
                )
            elif command.get("kind") in {"lease.attach", "lease.release", "lease.pools"}:
                outcome = lease_command_outcome(event.get("kind"), data)
            else:
                outcome = None
            record_command_receipt(controller.root, command, outcome=outcome)
            remove_command(source)
        if not pending:
            return


def _report_id(source: Path) -> str:
    return f"{source.parent.name}/{source.name}"


def _reject_report(
    controller: Controller,
    source: Path,
    reason: str,
    *,
    digest: str | None = None,
) -> None:
    report_id = _report_id(source)
    emit(
        controller,
        "notice",
        data={
            "kind": "workload.report_rejected",
            "report": source.name,
            "report_id": report_id,
            "reason": reason,
        },
        report_id=report_id,
        report_digest=digest,
        durable=False,
        snapshot=False,
    )
    controller.state.setdefault("report_acks", {})[report_id] = digest


def _report_batch(controller: Controller, limit: int) -> list[tuple[Path, object | None]]:
    """Round-robin pending reports so one noisy job cannot starve another."""

    if limit <= 0:
        return []
    streams = report_streams(controller.root)
    job_ids = [job_id for job_id, _ in streams]
    if not streams:
        return []
    if controller.report_cursor in job_ids:
        pivot = job_ids.index(controller.report_cursor) + 1
        streams = streams[pivot:] + streams[:pivot]

    batch: list[tuple[Path, object | None]] = []
    exhausted: set[str] = set()
    try:
        while len(batch) < limit:
            added = False
            for job_id, reports in streams:
                if job_id in exhausted:
                    continue
                try:
                    item = next(reports)
                except StopIteration:
                    exhausted.add(job_id)
                    continue
                batch.append(item)
                added = True
                if len(batch) == limit:
                    break
            if not added:
                break
    finally:
        for _, reports in streams:
            close = getattr(reports, "close", None)
            if close is not None:
                close()
    if batch:
        controller.report_cursor = batch[-1][0].parent.name
    return batch


def _ingest_reports(controller: Controller, limit: int = MAX_REPORTS_PER_TICK) -> None:
    """Validate one bounded report batch and acknowledge it after its commit."""

    with group_commit(controller):
        _apply_report_batch(controller, limit)


def _apply_report_batch(controller: Controller, limit: int) -> None:
    acknowledged: list[tuple[Path, str | None]] = []
    new_report_ids: list[str] = []
    for source, document in _report_batch(controller, limit):
        try:
            retained, retained_digest = report_was_accepted(controller.root, source)
        except (OSError, StorageError) as exc:
            _storage_notice(controller, "read_report_receipt", _report_id(source), exc)
            continue
        if retained:
            acknowledged.append((source, retained_digest))
            continue
        if document is None:
            _reject_report(controller, source, "unreadable_report")
            acknowledged.append((source, None))
            new_report_ids.append(_report_id(source))
            continue
        try:
            event = validate_event(document)
        except (TypeError, ValueError) as exc:
            _reject_report(controller, source, str(exc))
            acknowledged.append((source, None))
            new_report_ids.append(_report_id(source))
            continue
        job_id = event["job_id"]
        digest = report_identity_digest(event)
        if source.parent.name != job_id:
            _reject_report(
                controller,
                source,
                "job_id does not match report directory",
                digest=digest,
            )
            acknowledged.append((source, digest))
            new_report_ids.append(_report_id(source))
            continue
        job = controller.state["jobs"].get(job_id)
        archived_job = None
        publication = None
        if job is None:
            # A worker cannot start before its job is known, but an external
            # publisher may win the controller's request-ingestion poll.
            if request_pending(controller.root, job_id):
                continue
            try:
                archived_job = find_archived_job(controller.root, job_id)
            except (OSError, StorageError) as exc:
                _storage_notice(controller, "read_archived_report_job", job_id, exc)
                continue
            if archived_job is not None:
                publication = (
                    artifact_publication(event["data"])
                    if event["kind"] == "workload.artifact"
                    else None
                )
                if publication is None:
                    _reject_report(
                        controller,
                        source,
                        "archived jobs accept strict artifact publications only",
                        digest=digest,
                    )
                    acknowledged.append((source, digest))
                    new_report_ids.append(_report_id(source))
                    continue
                job = copy.deepcopy(archived_job)
            else:
                _reject_report(
                    controller,
                    source,
                    f"unknown job {job_id}",
                    digest=digest,
                )
                acknowledged.append((source, digest))
                new_report_ids.append(_report_id(source))
                continue
        if event["kind"] == "workload.artifact":
            publication = artifact_publication(event["data"])
            if publication is not None:
                try:
                    _check_artifact_condition_conflict(job, publication)
                except StorageError as exc:
                    _reject_report(controller, source, str(exc), digest=digest)
                    acknowledged.append((source, digest))
                    new_report_ids.append(_report_id(source))
                    continue
        if not _report_capability_valid(job, event, controller.legacy_report_projects):
            _reject_report(controller, source, "invalid launch capability", digest=digest)
            acknowledged.append((source, digest))
            new_report_ids.append(_report_id(source))
            continue
        if archived_job is not None:
            apply_workload_event(job, event, recorded_at=utc_now())
            _retain_exact_artifact_evidence(
                controller, job, event, publication
            )
            _record_evacuation_checkpoint(controller, job, event, publication)
            archive_terminal_job(controller.root, job)
        journal_event = emit(
            controller,
            event["kind"],
            job_id=job_id,
            data=event["data"],
            occurred_at=event["occurred_at"],
            source_event_id=event["event_id"],
            source=event["source"],
            report_id=_report_id(source),
            report_digest=digest,
            durable=False,
            snapshot=False,
        )
        if archived_job is None:
            apply_workload_event(job, event, recorded_at=journal_event["recorded_at"])
            if event["kind"] == "workload.artifact":
                publication = artifact_publication(event["data"])
                if publication is not None:
                    _retain_exact_artifact_evidence(
                        controller, job, event, publication
                    )
                    _record_evacuation_checkpoint(controller, job, event, publication)
        if event["kind"] == "workload.artifact":
            _satisfy_artifact_waiters(
                controller,
                job,
                event,
                journal_event["event_id"],
            )
        controller.state.setdefault("report_acks", {})[_report_id(source)] = digest
        acknowledged.append((source, digest))
        new_report_ids.append(_report_id(source))

    if not acknowledged:
        return
    # An armed trigger is activated, and its first signal is decided, before
    # the immutable report receipt becomes visible to the producer.
    _activate_armed_evacuation(controller)
    _advance_evacuation(controller)

    def acknowledge() -> None:
        accept_reports(
            acknowledged,
            generation=int(controller.state.get("journal_generation", 0)),
        )
        report_acks = controller.state.setdefault("report_acks", {})
        for report_id in new_report_ids:
            report_acks.pop(report_id, None)

    if new_report_ids:
        # The inbox is acknowledged only after both the ordered events and
        # their cumulative workload projection are durable.
        after_commit(controller, acknowledge)
    else:
        # Only stale copies of already-receipted reports: nothing to commit.
        acknowledge()


def _heartbeat(controller: Controller) -> None:
    now = time.monotonic()
    if now - controller.last_heartbeat < 5:
        return
    controller.last_heartbeat = now
    controller.state["allocation"]["heartbeat_at"] = utc_now()
    # Output events are intentionally group-committed by the heartbeat or the
    # next durable lifecycle event. Never publish their watermark first.
    commit_snapshot(controller)


def _emit_gpu_health(
    controller: Controller,
    transitions: list[dict[str, Any]],
    *,
    request_id: object | None = None,
) -> None:
    data: dict[str, Any] = {
        "transitions": copy.deepcopy(transitions),
        "gpu_health": copy.deepcopy(controller.state["gpu_health"]),
    }
    if request_id is not None:
        data["request_id"] = request_id
    emit(controller, "resource.gpu_health_changed", data=data)


def _set_health_monitor_status(
    controller: Controller, status: str, *, error: str | None = None
) -> bool:
    health = controller.state["gpu_health"]
    monitor = health.setdefault("monitor", {})
    expected_steps = dict(sorted(controller.health_step_ids.items()))
    if (
        monitor.get("status") == status
        and monitor.get("error") == error
        and monitor.get("slurm_step_ids") == (expected_steps or None)
    ):
        return False
    monitor.update({"status": status, "error": error, "changed_at": utc_now()})
    monitor.pop("slurm_step_id", None)
    if expected_steps:
        monitor["slurm_step_ids"] = expected_steps
    else:
        monitor.pop("slurm_step_ids", None)
    return True


def _ingest_gpu_health(controller: Controller) -> None:
    if controller.gpu_health_mode == "off":
        return
    health = controller.state["gpu_health"]
    errors = health.setdefault("sample_errors", {})
    transitions: list[dict[str, Any]] = []
    sample_updated = False
    durable_changed = False
    for inventory_node in controller.inventory:
        source = controller.root / "health" / "samples" / f"{inventory_node.name}.json"
        if not source.exists():
            continue
        try:
            document = read_json(source)
            if not isinstance(document, dict):
                raise HealthError("health sample must be an object")
            expected_incarnation = (
                controller.allocation_incarnation.fingerprint_sha256
                if controller.allocation_incarnation is not None
                else None
            )
            if (
                expected_incarnation is not None
                and document.get("allocation_incarnation_sha256") != expected_incarnation
            ):
                raise HealthError("health sample belongs to another allocation incarnation")
            if document.get("health_worker_release_sha256") != controller.health_worker_release_sha256:
                raise HealthError("health sample belongs to another worker release")
            provenance = document.get("reservation_snapshot")
            if (
                not isinstance(provenance, dict)
                or provenance.get("source") != "state.json"
                or provenance.get("node") != inventory_node.name
                or type(provenance.get("available")) is not bool
            ):
                raise HealthError("health sample has invalid reservation snapshot provenance")
            provenance_incarnation = provenance.get("allocation_incarnation_sha256")
            if (
                expected_incarnation is not None
                and provenance_incarnation is not None
                and provenance_incarnation != expected_incarnation
            ):
                raise HealthError("reservation snapshot belongs to another allocation incarnation")
            before = health.get("nodes", {}).get(inventory_node.name, {}).get("last_sample_at")
            transitions.extend(
                ingest_health_sample(
                    health,
                    controller.inventory,
                    document,
                    sample_interval_seconds=controller.gpu_health_interval,
                )
            )
            after = health["nodes"][inventory_node.name].get("last_sample_at")
            if after != before:
                health["nodes"][inventory_node.name]["last_received_at"] = utc_now()
                sample_updated = True
        except (HealthError, OSError, StorageError) as exc:
            message = str(exc)
            if errors.get(inventory_node.name) != message:
                errors[inventory_node.name] = message
                durable_changed = True
            continue
        if inventory_node.name in errors:
            del errors[inventory_node.name]
            durable_changed = True
    monitor_errors = controller.health_monitor_errors
    monitor_status = "degraded" if errors or monitor_errors else "running"
    monitor_error = (
        "; ".join(f"{node}: {message}" for node, message in sorted(monitor_errors.items())) or None
    )
    if sample_updated and _set_health_monitor_status(
        controller, monitor_status, error=monitor_error
    ):
        durable_changed = True
    if transitions or durable_changed:
        _emit_gpu_health(controller, transitions)


def _health_step_name(controller: Controller, node: str) -> str:
    return f"{controller.health_step_name}-{node}"


def _health_monitor_matches(controller: Controller, node: str) -> list[SlurmStep]:
    matches = [
        step
        for step in controller.slurm_steps
        if step.name == _health_step_name(controller, node)
    ]
    return list({step.step_id: step for step in matches}.values())


def _stale_health_monitor_matches(controller: Controller, node: str) -> list[SlurmStep]:
    prefix = f"scruffy-health-{controller.allocation_incarnation.fingerprint_sha256[:12]}-"
    expected = _health_step_name(controller, node)
    return list(
        {
            step.step_id: step
            for step in controller.slurm_steps
            if step.name.startswith(prefix)
            and step.name.endswith(f"-{node}")
            and step.name != expected
        }.values()
    )


def _health_monitor_error(controller: Controller, node: str, error: str) -> None:
    controller.health_processes.pop(node, None)
    controller.health_step_ids.pop(node, None)
    controller.health_monitor_errors[node] = error
    controller.health_retry_at[node] = time.monotonic() + 5
    detail = "; ".join(
        f"{name}: {message}" for name, message in sorted(controller.health_monitor_errors.items())
    )
    if _set_health_monitor_status(controller, "error", error=detail):
        _emit_gpu_health(controller, [])


def _attach_health_monitor(controller: Controller, node: str, step: SlurmStep) -> None:
    controller.health_step_ids[node] = step.step_id
    controller.health_absence_confirmations[node] = 0
    controller.health_replaced_step_ids.pop(node, None)
    controller.health_monitor_errors.pop(node, None)
    current_status = controller.state["gpu_health"].get("monitor", {}).get("status", "starting")
    if current_status not in {"running", "degraded"}:
        current_status = "starting"
    error = (
        "; ".join(
            f"{name}: {message}"
            for name, message in sorted(controller.health_monitor_errors.items())
        )
        or None
    )
    if _set_health_monitor_status(controller, str(current_status), error=error):
        _emit_gpu_health(controller, [])


def _reconcile_health_process(controller: Controller, node: str) -> bool:
    """Return true when an existing client is still settling or was handled."""

    process = controller.health_processes.get(node)
    if process is None:
        return False
    if process.poll() is not None:
        _health_monitor_error(
            controller,
            node,
            f"health monitor srun exited with status {process.returncode}",
        )
        return True
    if controller.slurm_snapshot_at <= controller.health_launch_snapshot_at.get(node, 0):
        return True
    if controller.health_absence_confirmations.get(node, 0) < 1:
        controller.health_absence_confirmations[node] = 1
        return True
    signal_process(process, signal.SIGTERM)
    _health_monitor_error(controller, node, "Slurm no longer reports the health monitor step")
    return True


def _launch_health_monitor(controller: Controller, node: str) -> None:
    health_root = controller.root / "health"
    health_root.mkdir(parents=True, exist_ok=True)
    try:
        controller.health_processes[node] = subprocess.Popen(
            build_health_srun_argv(
                slurm_job_id=controller.slurm_job_id or "",
                name=_health_step_name(controller, node),
                root=controller.root,
                node_names=[node],
                gpus_per_node=len(controller.inventory[0].gpu_ids),
                interval=controller.gpu_health_interval,
                allocation_incarnation_sha256=(
                    controller.allocation_incarnation.fingerprint_sha256
                    if controller.allocation_incarnation is not None
                    else ""
                ),
                worker_release_sha256=controller.health_worker_release_sha256,
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=build_srun_environment(),
            start_new_session=True,
        )
        controller.health_launch_snapshot_at[node] = controller.slurm_snapshot_at
        controller.health_absence_confirmations[node] = 0
        controller.health_replaced_step_ids.pop(node, None)
        controller.health_monitor_errors.pop(node, None)
    except (OSError, ValueError) as exc:
        _health_monitor_error(controller, node, str(exc))
        return
    if _set_health_monitor_status(controller, "starting"):
        _emit_gpu_health(controller, [])


def _maintain_health_monitor(controller: Controller) -> None:
    if controller.launcher != "slurm" or controller.gpu_health_mode == "off":
        return
    for inventory_node in controller.inventory:
        node = inventory_node.name
        matches = _health_monitor_matches(controller, node)
        if len(matches) > 1:
            _health_monitor_error(controller, node, "multiple health monitor steps are live")
            continue
        if matches:
            _attach_health_monitor(controller, node, matches[0])
            continue
        stale_matches = _stale_health_monitor_matches(controller, node)
        if stale_matches:
            replaced = controller.health_replaced_step_ids.setdefault(node, set())
            try:
                for step in stale_matches:
                    if step.step_id not in replaced:
                        cancel_step(controller.slurm_job_id or "", step.step_id)
                        replaced.add(step.step_id)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                _health_monitor_error(controller, node, str(exc))
                continue
            controller.health_step_ids.pop(node, None)
            controller.health_retry_at[node] = time.monotonic() + 5
            controller.health_monitor_errors[node] = "replacing stale health monitor step"
            continue
        if _reconcile_health_process(controller, node):
            continue
        if (
            controller.slurm_snapshot_at == 0
            or controller.slurm_query_error
            or time.monotonic() < controller.health_retry_at.get(node, 0)
        ):
            continue
        _launch_health_monitor(controller, node)


def _stop_health_monitor(controller: Controller) -> None:
    if controller.launcher != "slurm" or controller.gpu_health_mode == "off":
        return
    for process in controller.health_processes.values():
        if process.poll() is None:
            signal_process(process, signal.SIGTERM)
    for step_id in controller.health_step_ids.values():
        try:
            cancel_step(controller.slurm_job_id or "", step_id)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            if _set_health_monitor_status(controller, "error", error=str(exc)):
                _emit_gpu_health(controller, [])
            return
    controller.health_processes.clear()
    controller.health_step_ids.clear()
    if _set_health_monitor_status(controller, "stopped"):
        _emit_gpu_health(controller, [])


def _drain_for_deadline(controller: Controller) -> None:
    """Stop new launches when the configured allocation shutdown window begins."""

    if controller.state.get("draining"):
        return
    allocation = controller.state.get("allocation")
    drain_at = allocation.get("automatic_drain_at") if isinstance(allocation, dict) else None
    if not isinstance(drain_at, str):
        return
    try:
        due = datetime.fromisoformat(drain_at)
    except ValueError:
        return
    if due.tzinfo is None:
        due = due.replace(tzinfo=UTC)
    if datetime.now(UTC) < due:
        return
    if controller.launcher == "slurm":
        if not allocation.get("placement_draining"):
            set_hold_drain(controller, allocation, True)
        return
    controller.state["draining"] = True
    controller.state["drain_requested"] = True
    allocation["state"] = "draining"
    emit(
        controller,
        "allocation.draining",
        data={
            "reason": "allocation_deadline",
            "drain_before_end_seconds": controller.drain_before_end_seconds,
        },
    )


def _pinned_terminal_job_ids(controller: Controller) -> set[str]:
    """Return terminal jobs that must stay in hot state for a later step.

    An in-progress evacuation needs its targets' full images to admit
    successors, and a lost task awaiting its automatic retry needs its argv
    and cwd until the next controller start admits that retry.
    """

    pinned: set[str] = set()
    evacuation = controller.state.get("evacuation")
    if isinstance(evacuation, dict) and evacuation.get("state") not in {
        "complete",
        "partial",
        "cancelled",
    }:
        pinned.update(evacuation.get("targets") or {})
    pinned.update(
        job["id"]
        for job in controller.state["jobs"].values()
        if job.get("state") in TERMINAL_JOB_STATES and _retry_pending(controller, job)
    )
    return pinned


def _apply_tick(controller: Controller) -> None:
    """Apply one poll iteration's transitions as one group commit.

    Every transition is journaled without a sync, then published by one
    journal sync and one snapshot replacement before any inbox item is
    acknowledged. Launch decisions follow this commit.
    """

    with group_commit(controller):
        _ingest_requests(controller)
        _ingest_commands(controller)
        _drain_for_deadline(controller)
        _evacuate_for_deadline(controller)
        _advance_evacuation(controller)
        drain_messages(controller)
        poll_processes(controller)
        observe_leases(controller)
        advance_releases(controller)
        if controller.auto_recovery_pending:
            controller.auto_recovery_pending = False
            _recover_lost_workflow_jobs(controller)
        _maintain_health_monitor(controller)
        _ingest_gpu_health(controller)
        # After poll_processes freed resources and read GPU identities, and
        # before schedule(), so sentinels are queued ahead of user work.
        advance_gpu_holds(controller)
        _ingest_reports(controller)
        # Replay can restore an armed operation and its exact publication
        # evidence without another report file being present.
        _activate_armed_evacuation(controller)
        _advance_evacuation(controller)
        # An evacuation completing with --resume-after must not reopen the
        # queue for one scheduling tick after the allocation's drain time.
        _drain_for_deadline(controller)
        _refresh_dependencies(controller)
        compact_journal(controller, pinned=_pinned_terminal_job_ids(controller))


def _serve(controller: Controller) -> None:
    def stop(_signum: int, _frame: Any) -> None:
        controller.stopping = True

    accept_known_requests(
        controller.root,
        controller.state["jobs"].keys(),
        on_error=lambda request_id, exc: _storage_notice(
            controller, "finish_known_request", request_id, exc
        ),
    )
    compact_report_receipts(controller.root)
    _discard_journaled_reports(controller)
    _discard_journaled_commands(controller)
    remove_cold_job_directories(controller.root, log_directories_to_keep(controller.state))
    previous_term = signal.signal(signal.SIGTERM, stop)
    previous_int = signal.signal(signal.SIGINT, stop)
    try:
        while True:
            _apply_tick(controller)
            if controller.stopping:
                begin_shutdown(controller)
                _stop_health_monitor(controller)
                if controller.launcher == "slurm" or not controller.running:
                    break
            else:
                schedule(controller)
                # Lease decisions follow placement, so queued work that
                # still fits nowhere is what drives new lease requests.
                with group_commit(controller):
                    plan_and_apply_leases(controller)
            _heartbeat(controller)
            write_lease_heartbeat(controller)
            time.sleep(controller.poll_interval)
        drain_messages(controller)
        poll_processes(controller)
        if controller.launcher == "slurm":
            with group_commit(controller):
                release_idle_on_shutdown(controller)
                controller.state["allocation"]["state"] = "controller_stopped"
                controller.state["allocation"]["controller_stopped_at"] = utc_now()
                emit(controller, "allocation.controller_stopped")
        else:
            controller.state["allocation"]["state"] = "ended"
            controller.state["allocation"]["finished_at"] = utc_now()
            emit(controller, "allocation.ended")
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)


def _evacuate_for_deadline(controller: Controller) -> None:
    """Start the same evacuation state machine at the configured deadline."""

    current = controller.state.get("evacuation") or {}
    if current and current.get("state") not in {"complete", "partial", "cancelled"}:
        return
    allocation = controller.state.get("allocation")
    evacuate_at = (
        allocation.get("automatic_evacuate_at")
        if isinstance(allocation, dict)
        else None
    )
    if not isinstance(evacuate_at, str):
        return
    try:
        due = datetime.fromisoformat(evacuate_at)
    except ValueError:
        return
    if due.tzinfo is None:
        due = due.replace(tzinfo=UTC)
    if datetime.now(UTC) < due:
        return
    request_id = "deadline-evacuation"
    if controller.allocation_incarnation is not None:
        request_id += f"-{controller.allocation_incarnation.fingerprint_sha256[:16]}"
    if request_id in controller.state.get("evacuation_requests", {}):
        return
    _begin_evacuation(
        controller,
        {
            "request_id": request_id,
            "scope": {},
            "resume_after": False,
            **({"kind": "evacuate_hold", "source_hold": "primary"}
               if controller.launcher == "slurm" else {}),
        },
        automatic=True,
    )


def run_controller(
    *,
    root: Path,
    inventory: tuple[NodeInventory, ...],
    launcher: str,
    allocation_id: str,
    controller_release: str | None = None,
    slurm_job_id: str | None = None,
    allocation_incarnation: AllocationIncarnation | None = None,
    poll_interval: float = 0.2,
    cancel_grace: float = 30,
    start_paused: bool = False,
    drain_before_end_seconds: float = 900,
    evacuate_before_end_seconds: float = 0,
    gpu_health_mode: str = "observe",
    gpu_isolation: str = "gpu",
    gpu_health_interval: float = 10,
    legacy_report_projects: tuple[str, ...] = (),
    lease_settings: LeaseSettings | None = None,
) -> None:
    """Own a queue until interrupted, retrying transient storage failures.

    A Slurm controller without ``slurm_job_id`` is a *hub*: it has no primary
    allocation and places work only on leases.
    """

    if launcher not in {"local", "slurm"}:
        raise ValueError(f"unknown launcher {launcher!r}")
    controller_release = _normalize_controller_release(controller_release)
    hub = launcher == "slurm" and not slurm_job_id
    if hub:
        if inventory or allocation_incarnation is not None:
            raise ValueError("a hub controller has no primary allocation inventory")
        if not allocation_id:
            raise ValueError("a hub controller needs a stable allocation ID")
        gpu_health_mode = "off"
    else:
        inventory = validate_inventory(inventory)
    if lease_settings is not None and launcher != "slurm":
        raise ValueError("lease pools require the Slurm launcher")
    if gpu_health_mode not in HEALTH_MODES:
        raise ValueError(f"unknown GPU health mode {gpu_health_mode!r}")
    if gpu_isolation not in GPU_ISOLATION_MODES:
        raise ValueError(f"unknown GPU isolation mode {gpu_isolation!r}")
    if poll_interval <= 0 or cancel_grace < 0 or drain_before_end_seconds < 0:
        raise ValueError(
            "poll interval must be positive; grace and drain window must be non-negative"
        )
    if evacuate_before_end_seconds < 0:
        raise ValueError("evacuate before-end window must be non-negative")
    if gpu_health_interval <= 0:
        raise ValueError("GPU health interval must be positive")
    if launcher == "local" and len(inventory) != 1:
        raise ValueError("the local launcher requires a one-node inventory")
    if launcher == "slurm" and not hub and allocation_id != slurm_job_id:
        raise ValueError("the Slurm allocation ID must equal its Slurm job ID")
    if launcher == "slurm" and not hub and (
        allocation_incarnation is None or allocation_incarnation.slurm_job_id != slurm_job_id
    ):
        raise ValueError("a matching Slurm allocation incarnation is required")
    if launcher == "local" and allocation_incarnation is not None:
        raise ValueError("local launchers cannot have a Slurm allocation incarnation")
    if (
        launcher == "slurm"
        and gpu_health_mode != "off"
        and len({len(node.gpu_ids) for node in inventory}) != 1
    ):
        raise ValueError("GPU health monitoring requires homogeneous GPU counts")

    root = ensure_layout(root)
    with controller_lock(root):
        while True:
            controller: Controller | None = None
            try:
                controller = _initialize_controller(
                    root=root,
                    inventory=inventory,
                    launcher=launcher,
                    allocation_id=allocation_id,
                    controller_release=controller_release,
                    slurm_job_id=slurm_job_id,
                    allocation_incarnation=allocation_incarnation,
                    poll_interval=poll_interval,
                    cancel_grace=cancel_grace,
                    start_paused=start_paused,
                    drain_before_end_seconds=drain_before_end_seconds,
                    evacuate_before_end_seconds=evacuate_before_end_seconds,
                    gpu_health_mode=gpu_health_mode,
                    gpu_isolation=gpu_isolation,
                    legacy_report_projects=legacy_report_projects,
                    gpu_health_interval=gpu_health_interval,
                    lease_settings=lease_settings,
                )
                _serve(controller)
                return
            except (OSError, TransientStorageError) as exc:
                if launcher != "slurm":
                    raise
                print(
                    "scruffy: shared storage unavailable; "
                    f"retrying in {STORAGE_RETRY_SECONDS}s: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                if controller is not None:
                    if controller.running:
                        abandon_processes(controller)
                    try:
                        controller.journal.close()
                    except OSError:
                        pass
            time.sleep(STORAGE_RETRY_SECONDS)
