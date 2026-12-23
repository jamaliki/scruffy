"""Non-blocking producer and observation functions used by the CLI."""

from __future__ import annotations

import copy
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from .bulk import cancel_preview, cancel_selector
from .hold_swap import swap_plan
from .leases import LeaseSettings, is_live, lease_settings_from_dict, pool_options
from .models import (
    DEFAULT_PROJECT,
    TERMINAL_JOB_STATES,
    NodeInventory,
    ResourceRequest,
    is_system_job,
    job_project,
    normalize_priority,
    normalize_project_id,
)
from .protocol import validate_event
from .storage import (
    StorageError,
    command_receipt,
    create_job_id,
    find_archived_job,
    list_archived_workflow,
    list_requests,
    load_state,
    queue_id,
    read_event_page,
    read_output,
    read_state_cursor,
    report_acknowledged,
    submit_command,
    submit_report,
    submit_request,
    submit_submission,
    utc_now,
)
from .submissions import normalize_inherit_slot, submission_summary, workflow_submission
from .summary import build_summary, explain_job, lease_summary, state_cursor
from .workflows import (
    select_task_attempts,
    validate_recovery_policy,
    validate_workflows,
)


def _workflow_fields(
    workflow_id: str | None,
    task_id: str | None,
    needs: Sequence[Mapping[str, str]] | None,
    wait_for: Sequence[Mapping[str, str]] | None,
    recovery: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate one task's local metadata without requiring upstream jobs yet."""

    dependencies = () if needs is None else needs
    conditions = () if wait_for is None else wait_for
    candidate: dict[str, object] = {
        "needs": dependencies,
        "wait_for": conditions,
    }
    if workflow_id is not None:
        candidate["workflow_id"] = workflow_id
    if task_id is not None:
        candidate["task_id"] = task_id
    if recovery is not None:
        candidate["recovery"] = recovery
    validate_workflows([candidate])
    if workflow_id is None:
        return {}
    return {
        "workflow_id": workflow_id,
        "task_id": task_id,
        "needs": [dict(need) for need in dependencies],
        "wait_for": [dict(condition) for condition in conditions],
        **({"recovery": copy.deepcopy(recovery)} if recovery is not None else {}),
    }


def submit_job(
    root: Path,
    *,
    argv: list[str],
    name: str,
    cwd: Path,
    environment: dict[str, str],
    request: ResourceRequest,
    request_id: str | None,
    project_id: str = DEFAULT_PROJECT,
    workflow_id: str | None = None,
    task_id: str | None = None,
    needs: Sequence[Mapping[str, str]] | None = None,
    wait_for: Sequence[Mapping[str, str]] | None = None,
    recovery: Mapping[str, Any] | None = None,
    priority: int = 0,
    inherit_slot: bool = False,
) -> dict[str, Any]:
    """Durably enqueue a job and return immediately with its stable job ID.

    ``priority`` (default 0, from -1000 to 1000) places higher values first,
    ahead of project fair share and FIFO order. ``inherit_slot`` (workflow
    tasks with ``needs`` only) places the task first on the nodes its last
    upstream task just freed, if it fits there.
    """

    if not argv or not all(isinstance(item, str) and item for item in argv):
        raise ValueError("command must contain at least one non-empty argument")
    if not name.strip():
        raise ValueError("name must not be empty")
    project_id = normalize_project_id(project_id)
    priority = normalize_priority(priority)
    inherit_slot = normalize_inherit_slot(
        inherit_slot, needs if workflow_id is not None else None
    )
    job_id = create_job_id(request_id, project_id=project_id)
    spec = {
        "v": 1,
        "job_id": job_id,
        "request_id": request_id,
        "name": name,
        "submitted_at": utc_now(),
        "argv": argv,
        "cwd": str(cwd.expanduser().resolve()),
        "env": dict(sorted(environment.items())),
        "resources": request.to_dict(),
        **({"project_id": project_id} if project_id != DEFAULT_PROJECT else {}),
        **_workflow_fields(workflow_id, task_id, needs, wait_for, recovery),
        **({"priority": priority} if priority else {}),
        **({"inherit_slot": True} if inherit_slot else {}),
    }
    job_id, deduplicated = submit_request(root, spec)
    return {
        "job_id": job_id,
        "project_id": project_id,
        "state": "submitted",
        "deduplicated": deduplicated,
    }


def _current_inventory(root: Path) -> tuple[NodeInventory, ...] | None:
    """Use a local fit check only when the primary is the entire capacity."""

    snapshot = load_state(root)
    nodes = snapshot.get("nodes") if isinstance(snapshot, dict) else None
    if not isinstance(nodes, dict) or not nodes:
        return None
    if snapshot.get("lease_autoscale") or snapshot.get("lease_pools") or any(
        is_live(lease) for lease in snapshot.get("leases", {}).values()
    ):
        # Do not reject work that fits a lease, or combine nodes from different
        # allocations. The controller checks each allocation during admission.
        return None
    return tuple(
        NodeInventory.from_dict(node["capacity"])
        for node in nodes.values()
        if isinstance(node, dict) and isinstance(node.get("capacity"), dict)
    )


def validate_workflow(
    root: Path,
    *,
    request_id: str,
    workflow_id: str,
    tasks: Sequence[Mapping[str, Any]],
    project_id: str = DEFAULT_PROJECT,
) -> dict[str, Any]:
    """Preflight a complete DAG with the same constructor used by submission."""

    document = workflow_submission(
        request_id=request_id,
        workflow_id=workflow_id,
        tasks=tasks,
        project_id=project_id,
        inventory=_current_inventory(root),
    )
    return {"valid": True, **submission_summary(document)}


def submit_workflow(
    root: Path,
    *,
    request_id: str,
    workflow_id: str,
    tasks: Sequence[Mapping[str, Any]],
    project_id: str = DEFAULT_PROJECT,
) -> dict[str, Any]:
    """Durably enqueue an explicit DAG as one all-or-nothing submission."""

    document = workflow_submission(
        request_id=request_id,
        workflow_id=workflow_id,
        tasks=tasks,
        project_id=project_id,
        inventory=_current_inventory(root),
    )
    _, deduplicated = submit_submission(root, document)
    return {
        "state": "submitted",
        "deduplicated": deduplicated,
        **submission_summary(document),
    }


def publish_event(
    root: Path,
    *,
    job_id: str,
    kind: str,
    data: dict[str, Any],
    event_id: str | None = None,
    occurred_at: str | None = None,
    source: dict[str, str] | None = None,
    wait: bool = False,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Spool an event; ``event_id`` deduplicates across retained generations."""

    report_source = {} if source is None else dict(source)
    launch_token = os.environ.get("SCRUFFY_LAUNCH_TOKEN")
    if launch_token is not None:
        report_source.setdefault("launch_token", launch_token)
    document = validate_event(
        {
            "v": 1,
            "event_id": (
                f"event-{uuid.uuid4().hex}" if event_id is None else event_id
            ),
            "job_id": job_id,
            "occurred_at": utc_now() if occurred_at is None else occurred_at,
            "kind": kind,
            "source": report_source,
            "data": data,
        }
    )
    published_id, deduplicated = submit_report(root, document)
    result = {
        "event_id": published_id,
        "job_id": document["job_id"],
        "state": "spooled",
        "deduplicated": deduplicated,
    }
    if not wait:
        return result
    acknowledged, identity = wait_for_event_ack(
        root, job_id=document["job_id"], event_id=published_id, timeout=timeout
    )
    return {
        **result,
        "state": "accepted" if identity is not None else "rejected",
        "acknowledged": acknowledged,
        "identity_sha256": identity,
    }


def wait_for_event_ack(
    root: Path,
    *,
    job_id: str,
    event_id: str,
    timeout: float | None = None,
) -> tuple[bool, str | None]:
    """Wait for the controller's immutable receipt for one producer event."""

    if not isinstance(job_id, str) or not job_id:
        raise ValueError("job_id must be a non-empty string")
    if not isinstance(event_id, str) or not event_id:
        raise ValueError("event_id must be a non-empty string")
    if timeout is not None and timeout < 0:
        raise ValueError("timeout must be non-negative")
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        receipt = report_acknowledged(root, job_id, event_id)
        if receipt[0]:
            return receipt
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for event acknowledgement {event_id}")
        time.sleep(0.05)


def cancel_job(root: Path, job_id: str) -> dict[str, Any]:
    """Request cancellation asynchronously and return its correlation ID."""

    request_id = submit_command(
        root,
        {"kind": "cancel", "job_id": job_id, "submitted_at": utc_now()},
    )
    return {"job_id": job_id, "request_id": request_id, "state": "cancel_requested"}


def _bulk_selector(
    *,
    job_ids: Sequence[str] | None,
    states: Sequence[str] | None,
    project_id: str | None,
    workflow_id: str | None,
    workflow_id_prefix: str | None,
    request_id_prefix: str | None,
    name_prefix: str | None,
    submitted_before: str | None,
) -> dict[str, Any]:
    return cancel_selector(
        {
            "job_ids": None if job_ids is None else list(job_ids),
            "states": None if states is None else list(states),
            "project_id": project_id,
            "workflow_id": workflow_id,
            "workflow_id_prefix": workflow_id_prefix,
            "request_id_prefix": request_id_prefix,
            "name_prefix": name_prefix,
            "submitted_before": submitted_before,
        }
    )


def cancel_jobs(
    root: Path,
    *,
    job_ids: Sequence[str] | None = None,
    states: Sequence[str] | None = None,
    project_id: str | None = None,
    workflow_id: str | None = None,
    workflow_id_prefix: str | None = None,
    request_id_prefix: str | None = None,
    name_prefix: str | None = None,
    submitted_before: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Request cancellation of many jobs with one durable, idempotent command.

    The controller resolves the selector once against its hot state, cancels
    the matches over as many ticks as needed, and records one summary outcome.
    Reusing ``request_id`` with the same selector is a safe retry.
    """

    selector = _bulk_selector(
        job_ids=job_ids,
        states=states,
        project_id=project_id,
        workflow_id=workflow_id,
        workflow_id_prefix=workflow_id_prefix,
        request_id_prefix=request_id_prefix,
        name_prefix=name_prefix,
        submitted_before=submitted_before,
    )
    if request_id is None:
        request_id = f"cancel-jobs-{uuid.uuid4().hex}"
    if (
        not isinstance(request_id, str)
        or not request_id.strip()
        or "/" in request_id
        or len(request_id) > 200
    ):
        raise ValueError("request_id must be a non-empty path-safe string")
    submit_command(
        root,
        {"kind": "cancel_jobs", "request_id": request_id, "selector": selector},
    )
    return {"request_id": request_id, "state": "cancel_requested", "selector": selector}


def preview_cancel_jobs(
    root: Path,
    *,
    job_ids: Sequence[str] | None = None,
    states: Sequence[str] | None = None,
    project_id: str | None = None,
    workflow_id: str | None = None,
    workflow_id_prefix: str | None = None,
    request_id_prefix: str | None = None,
    name_prefix: str | None = None,
    submitted_before: str | None = None,
) -> dict[str, Any]:
    """Report what a bulk cancellation would match now, without changing it."""

    selector = _bulk_selector(
        job_ids=job_ids,
        states=states,
        project_id=project_id,
        workflow_id=workflow_id,
        workflow_id_prefix=workflow_id_prefix,
        request_id_prefix=request_id_prefix,
        name_prefix=name_prefix,
        submitted_before=submitted_before,
    )
    state = status(root)
    return {
        "dry_run": True,
        "selector": selector,
        "as_of_cursor": state_cursor(state),
        **cancel_preview(state["jobs"].values(), selector),
    }


def wait_for_command(
    root: Path, request_id: str, *, timeout: float | None = None
) -> dict[str, Any]:
    """Wait until the controller has handled one command; return its receipt.

    A bulk cancellation's receipt carries its summary ``outcome``.
    """

    if timeout is not None and timeout < 0:
        raise ValueError("timeout must be non-negative")
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        receipt = command_receipt(root, request_id)
        if receipt is not None:
            return receipt
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for command {request_id}")
        time.sleep(0.2)


def drain_queue(root: Path) -> dict[str, Any]:
    """Disable launches for this allocation; running jobs continue."""

    request_id = submit_command(root, {"kind": "drain", "submitted_at": utc_now()})
    return {"request_id": request_id, "state": "drain_requested"}


def resume_queue(root: Path) -> dict[str, Any]:
    """Resume launches after an explicit drain or controller-recovery pause."""

    request_id = submit_command(root, {"kind": "resume", "submitted_at": utc_now()})
    return {"request_id": request_id, "state": "resume_requested"}


def _lease_request_id(request_id: str | None) -> str | None:
    if request_id is None:
        return None
    if (
        not isinstance(request_id, str)
        or not request_id.strip()
        or "/" in request_id
        or len(request_id) > 200
    ):
        raise ValueError("request_id must be a non-empty path-safe string")
    return request_id


def attach_lease(
    root: Path,
    slurm_job_id: str,
    *,
    gpus_per_node: int | None = None,
    cpus_per_node: int | None = None,
    memory_gb_per_node: int | None = None,
    projects: Sequence[str] | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Ask the controller to place work on another allocation the user holds.

    Scruffy never cancels an attached allocation; releasing it only stops
    placement. Optional caps limit what Scruffy manages on each node, and
    ``projects`` restricts which projects may use it.
    """

    slurm_job_id = str(slurm_job_id).strip()
    if not slurm_job_id.isascii() or not slurm_job_id.isdecimal():
        raise ValueError("slurm_job_id must be a numeric Slurm job ID")
    command: dict[str, Any] = {"kind": "lease.attach", "slurm_job_id": slurm_job_id}
    for key, value in (
        ("gpus_per_node", gpus_per_node),
        ("cpus_per_node", cpus_per_node),
        ("memory_gb_per_node", memory_gb_per_node),
    ):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
        command[key] = value
    if projects:
        command["projects"] = sorted({normalize_project_id(item) for item in projects})
    stable = _lease_request_id(request_id)
    if stable is None:
        command["submitted_at"] = utc_now()
    else:
        # Identical retries with one request ID must produce identical commands.
        command["request_id"] = stable
    request_id = submit_command(root, command)
    return {
        "request_id": request_id,
        "state": "lease_attach_requested",
        "slurm_job_id": slurm_job_id,
    }


def release_lease(
    root: Path, lease_id: str, *, request_id: str | None = None
) -> dict[str, Any]:
    """Stop placing work on a lease and give it back once its jobs finish.

    ``lease_id`` may also be the lease's Slurm job ID.
    """

    if not isinstance(lease_id, str) or not lease_id.strip():
        raise ValueError("lease_id must be a non-empty string")
    command: dict[str, Any] = {"kind": "lease.release", "lease_id": lease_id.strip()}
    stable = _lease_request_id(request_id)
    if stable is None:
        command["submitted_at"] = utc_now()
    else:
        command["request_id"] = stable
    request_id = submit_command(root, command)
    return {"request_id": request_id, "state": "lease_release_requested", "lease_id": lease_id}


def set_pools(
    root: Path, settings: LeaseSettings | None, *, request_id: str | None = None
) -> dict[str, Any]:
    """Replace the pools of a running controller, or turn them off with None."""

    command: dict[str, Any] = {
        "kind": "lease.pools",
        "settings": settings.to_dict() if settings is not None else None,
    }
    stable = _lease_request_id(request_id)
    if stable is None:
        command["submitted_at"] = utc_now()
    else:
        command["request_id"] = stable
    request_id = submit_command(root, command)
    return {"request_id": request_id, "state": "pools_requested"}


def check_pools(root: Path, settings: LeaseSettings) -> dict[str, Any]:
    """Report which waiting jobs these pools could take, without changing anything."""

    waiting = [
        job
        for job in status(root)["jobs"].values()
        if job.get("state") in {"queued", "blocked"} and not is_system_job(job)
    ]
    accepted = {pool.name: 0 for pool in settings.pools}
    refused: dict[str, dict[str, int]] = {pool.name: {} for pool in settings.pools}
    uncovered = []
    for job in waiting:
        options = pool_options(settings, ResourceRequest.from_dict(job["request"]), job_project(job))
        for option in options:
            if option["fits"]:
                accepted[option["pool"]] += 1
            else:
                reasons = refused[option["pool"]]
                reasons[option["reason"]] = reasons.get(option["reason"], 0) + 1
        if not any(option["fits"] for option in options):
            uncovered.append(job)
    return {
        "waiting_jobs": len(waiting),
        "covered_jobs": len(waiting) - len(uncovered),
        "pools": {
            name: {"accepts": count, "refuses": dict(sorted(refused[name].items()))}
            for name, count in accepted.items()
        },
        "uncovered": [
            {"job_id": job["id"], "name": job.get("name")} for job in uncovered[:20]
        ],
    }


def change_hold_placement(
    root: Path, hold: str, *, draining: bool, request_id: str | None = None
) -> dict[str, Any]:
    if not isinstance(hold, str) or not hold.strip() or type(draining) is not bool:
        raise ValueError("give a hold and a boolean drain flag")
    stable = _lease_request_id(request_id)
    request_id = submit_command(root, {
        "kind": "hold.placement", "request_id": stable, "hold": hold, "draining": draining,
    })
    return {"request_id": request_id, "state": "hold_placement_requested", "hold": hold}


def swap_holds(
    root: Path, source: str, destination: str, *,
    dry_run: bool = False, request_id: str | None = None,
) -> dict[str, Any]:
    """Preview or submit a durable hold swap using an existing or pending Slurm hold."""

    if not isinstance(source, str) or not source.strip() or (
        not isinstance(destination, str) or not destination.isascii() or not destination.isdecimal()
    ):
        raise ValueError("give a source hold and a numeric destination Slurm job ID")
    if dry_run:
        state = load_state(root)
        configuration = (state.get("allocation") or {}).get("lease_settings")
        settings = lease_settings_from_dict(configuration) if configuration else None
        return {"dry_run": True, **swap_plan(state, source, destination, time.time(), settings=settings)}
    stable = _lease_request_id(request_id)
    request_id = submit_command(root, {
        "kind": "lease.swap", "request_id": stable, "source_hold": source,
        "retry_on_hold": destination,
    })
    return {"request_id": request_id, "state": "swap_requested"}


def leases(root: Path) -> dict[str, Any]:
    """Return live leases, recent endings, pool backoff, and lease capacity."""

    state = status(root)
    allocation = state.get("allocation") if isinstance(state.get("allocation"), dict) else {}
    return {
        "v": 1,
        "queue_id": state.get("queue_id"),
        "as_of_cursor": state_cursor(state),
        "mode": (allocation or {}).get("mode", "allocation"),
        **lease_summary(state),
    }


def request_evacuation(
    root: Path,
    *,
    job_id: str | None = None,
    project_id: str | None = None,
    workflow_id: str | None = None,
    request_id: str | None = None,
    resume_after: bool = False,
    after_task: str | None = None,
    after_artifact: str | None = None,
    retry_on_hold: str | None = None,
    source_hold: str | None = None,
) -> dict[str, Any]:
    """Durably request one scoped allocation evacuation."""

    if job_id is not None and (project_id is not None or workflow_id is not None):
        raise ValueError("--job cannot be combined with project or workflow")
    if workflow_id is not None and project_id is None:
        raise ValueError("workflow evacuation requires a project")
    if (after_task is None) != (after_artifact is None):
        raise ValueError("after_task and after_artifact must be provided together")
    if (after_task is not None) and (project_id is None or workflow_id is None):
        raise ValueError("artifact-triggered evacuation requires project and workflow")
    scope: dict[str, str] = {}
    if job_id is not None:
        if not isinstance(job_id, str) or not job_id.strip() or "/" in job_id:
            raise ValueError("job_id must be a non-empty path-safe string")
        scope["job_id"] = job_id
    if project_id is not None:
        scope["project_id"] = normalize_project_id(project_id)
    if workflow_id is not None:
        if not isinstance(workflow_id, str) or not workflow_id.strip():
            raise ValueError("workflow_id must be a non-empty string")
        scope["workflow_id"] = workflow_id
    if request_id is None:
        request_id = f"evacuate-{uuid.uuid4().hex}"
    if (
        not isinstance(request_id, str)
        or not request_id.strip()
        or "/" in request_id
        or len(request_id) > 200
    ):
        raise ValueError("request_id must be a non-empty path-safe string")
    if not isinstance(resume_after, bool):
        raise TypeError("resume_after must be a boolean")
    if retry_on_hold is not None and (
        (job_id is None and source_hold is None)
        or not isinstance(retry_on_hold, str)
        or not retry_on_hold.isascii()
        or not retry_on_hold.isdecimal()
    ):
        raise ValueError("retry_on_hold requires a single job or source hold and a numeric Slurm job ID")
    if source_hold is not None and (
        not isinstance(source_hold, str) or not source_hold.strip() or after_task or resume_after
    ):
        raise ValueError("hold evacuation cannot use --resume-after or a trigger")
    destination = {"retry_on_hold": retry_on_hold} if retry_on_hold is not None else {}
    source = {"source_hold": source_hold} if source_hold is not None else {}
    trigger = None
    if after_task is not None and after_artifact is not None:
        if (
            not isinstance(after_task, str)
            or not after_task.strip()
            or len(after_task) > 256
            or any(ord(character) < 32 for character in after_task)
        ):
            raise ValueError("after_task must be a non-empty string")
        if (
            not isinstance(after_artifact, str)
            or not after_artifact.strip()
            or len(after_artifact) > 256
            or any(ord(character) < 32 for character in after_artifact)
        ):
            raise ValueError("after_artifact must be a non-empty string")
        trigger = {"task_id": after_task, "artifact_id": after_artifact}
    submit_command(
        root,
        {
            "kind": "evacuate_hold" if source else ("evacuate_to_hold" if destination else "evacuate"),
            "request_id": request_id,
            "scope": scope,
            "resume_after": resume_after,
            **destination,
            **source,
            **({"trigger": trigger} if trigger is not None else {}),
        },
    )
    return {
        "request_id": request_id,
        "state": "evacuation_requested",
        "scope": scope,
        "resume_after": resume_after,
        **destination,
        **source,
        **({"trigger": trigger} if trigger is not None else {}),
    }


def cancel_evacuation(
    root: Path,
    request_id: str,
    *,
    cancel_request_id: str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Durably cancel one known evacuation without touching its jobs."""

    if (
        not isinstance(request_id, str)
        or not request_id.strip()
        or "/" in request_id
        or len(request_id) > 200
    ):
        raise ValueError("request_id must be a non-empty path-safe string")
    if cancel_request_id is None:
        cancel_request_id = f"evacuate-cancel-{uuid.uuid4().hex}"
    if (
        not isinstance(cancel_request_id, str)
        or not cancel_request_id.strip()
        or "/" in cancel_request_id
        or len(cancel_request_id) > 200
    ):
        raise ValueError("cancel_request_id must be a non-empty path-safe string")
    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean")
    submit_command(
        root,
        {
            "kind": "evacuate_cancel",
            "request_id": cancel_request_id,
            "evacuation_request_id": request_id,
            "resume": resume,
        },
    )
    return {
        "request_id": cancel_request_id,
        "cancel_request_id": cancel_request_id,
        "evacuation_request_id": request_id,
        "state": "evacuation_cancel_requested",
        "resume": resume,
    }


def wait_for_evacuation(
    root: Path, request_id: str, *, timeout: float | None = None
) -> dict[str, Any]:
    """Wait for a terminal evacuation outcome or command rejection."""

    if not isinstance(request_id, str) or not request_id:
        raise ValueError("request_id must be a non-empty string")
    if timeout is not None and timeout < 0:
        raise ValueError("timeout must be non-negative")
    deadline = None if timeout is None else time.monotonic() + timeout
    discovered_deadline: float | None = None
    while True:
        snapshot = status(root)
        evacuation = snapshot.get("evacuation")
        if isinstance(evacuation, dict) and evacuation.get("request_id") == request_id:
            if deadline is None:
                target_deadlines = [
                    item.get("deadline_at")
                    for item in (evacuation.get("targets") or {}).values()
                    if isinstance(item, dict)
                ]
                parsed = []
                for value in target_deadlines:
                    if isinstance(value, str):
                        try:
                            parsed_at = datetime.fromisoformat(value)
                            parsed.append(
                                time.monotonic()
                                + max(
                                    0,
                                    (
                                        parsed_at - datetime.now(parsed_at.tzinfo)
                                    ).total_seconds(),
                                )
                            )
                        except (TypeError, ValueError):
                            continue
                if parsed:
                    discovered_deadline = max(parsed) + 1
                elif evacuation.get("state") in {"requested", "armed", "awaiting_hold", "placing"}:
                    discovered_deadline = time.monotonic() + 60
                else:
                    discovered_deadline = time.monotonic() + 1
                deadline = discovered_deadline
            if evacuation.get("state") in {"complete", "partial", "cancelled"}:
                return evacuation
        history = snapshot.get("evacuation_history")
        if isinstance(history, dict):
            previous = history.get(request_id)
            if isinstance(previous, dict) and previous.get("state") in {
                "complete",
                "partial",
                "cancelled",
            }:
                return previous
        if not isinstance(evacuation, dict) or evacuation.get("request_id") != request_id:
            receipt = command_receipt(root, request_id)
            outcome = receipt.get("outcome") if receipt else None
            if isinstance(outcome, dict) and outcome.get("state") == "rejected":
                return {"request_id": request_id, **outcome}
            command = receipt.get("command") if receipt else None
            if (
                outcome is None
                and isinstance(command, dict)
                and command.get("kind") in {"evacuate_to_hold", "evacuate_hold", "lease.swap"}
            ):
                return {
                    "request_id": request_id,
                    "state": "rejected",
                    "reason": "the controller does not support this hold operation",
                }
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for evacuation {request_id}")
        time.sleep(0.2)


def quarantine_gpu(
    root: Path, node: str, uuid: str, *, reason: str | None = None
) -> dict[str, Any]:
    """Asynchronously stop one known physical GPU from future placement."""

    _validate_gpu_identity(node, uuid)
    if reason is not None and (
        not isinstance(reason, str) or not reason.strip() or len(reason) > 1024
    ):
        raise ValueError("reason must be 1-1024 characters when provided")
    command = {
        "kind": "gpu.quarantine",
        "node": node,
        "uuid": uuid,
        "submitted_at": utc_now(),
    }
    if reason:
        command["reason"] = reason
    request_id = submit_command(root, command)
    return {
        "request_id": request_id,
        "node": node,
        "uuid": uuid,
        "state": "gpu_quarantine_requested",
    }


def clear_gpu_quarantine(root: Path, node: str, uuid: str) -> dict[str, Any]:
    """Asynchronously clear one known physical GPU's sticky quarantine."""

    _validate_gpu_identity(node, uuid)
    request_id = submit_command(
        root,
        {
            "kind": "gpu.clear",
            "node": node,
            "uuid": uuid,
            "submitted_at": utc_now(),
        },
    )
    return {
        "request_id": request_id,
        "node": node,
        "uuid": uuid,
        "state": "gpu_clear_requested",
    }


def reprobe_gpu(root: Path, node: str, uuid: str) -> dict[str, Any]:
    """Asynchronously revalidate and release one automatic GPU quarantine."""

    _validate_gpu_identity(node, uuid)
    request_id = submit_command(
        root,
        {
            "kind": "gpu.reprobe",
            "node": node,
            "uuid": uuid,
            "submitted_at": utc_now(),
        },
    )
    return {
        "request_id": request_id,
        "node": node,
        "uuid": uuid,
        "state": "gpu_reprobe_requested",
    }


def _validate_gpu_identity(node: str, uuid: str) -> None:
    if not isinstance(node, str) or not node or node.strip() != node:
        raise ValueError("node must be a non-empty trimmed string")
    if not isinstance(uuid, str) or not uuid or uuid.strip() != uuid:
        raise ValueError("uuid must be a non-empty trimmed string")


def _submitted_from_spec(
    job_id: str, spec: dict[str, Any] | None
) -> dict[str, Any]:
    """Build the small state view used before controller admission."""

    document = spec or {}
    valid = spec is not None and spec.get("job_id") == job_id
    valid = valid and all(
        key in document for key in ("name", "submitted_at", "resources")
    )
    try:
        project_id = normalize_project_id(document.get("project_id"))
    except ValueError:
        project_id = DEFAULT_PROJECT
        valid = False
    workflow: dict[str, Any] = {}
    workflow_id, task_id = document.get("workflow_id"), document.get("task_id")
    needs = document.get("needs", [])
    wait_for = document.get("wait_for", [])
    recovery = document.get("recovery")
    if (
        workflow_id is not None
        or task_id is not None
        or needs
        or wait_for
        or "recovery" in document
    ):
        if (
            isinstance(workflow_id, str)
            and isinstance(task_id, str)
            and isinstance(needs, list)
            and all(isinstance(need, dict) for need in needs)
            and isinstance(wait_for, list)
            and all(isinstance(condition, dict) for condition in wait_for)
        ):
            workflow = {
                "workflow_id": workflow_id,
                "task_id": task_id,
                "needs": copy.deepcopy(needs),
                "wait_for": copy.deepcopy(wait_for),
            }
            if "recovery" in document:
                if recovery is None:
                    valid = False
                else:
                    try:
                        workflow["recovery"] = validate_recovery_policy(recovery)
                    except ValueError:
                        valid = False
        else:
            valid = False
    submitted = {
        "id": job_id,
        "project_id": project_id,
        "name": str(document.get("name", "invalid")),
        "state": "submitted",
        "submitted_at": document.get("submitted_at"),
        "request": copy.deepcopy(document.get("resources")),
        "assignment": None,
        "reason": None if valid else "invalid_request",
        "error": None if valid else "request awaits controller rejection",
        **workflow,
    }
    return submitted


def _scope_state(state: dict[str, Any], project_id: str) -> dict[str, Any]:
    """Filter job-specific state while retaining global allocation capacity."""

    jobs = state.get("jobs", {})
    state["jobs"] = {
        key: job for key, job in jobs.items() if job_project(job) == project_id
    }
    by_project = state.get("archived_project_counts")
    if isinstance(by_project, dict):
        archived_counts = by_project.get(project_id, {})
    elif project_id == DEFAULT_PROJECT:
        archived_counts = state.get("archived_counts", {})
    else:
        archived_counts = {}
    state["archived_counts"] = copy.deepcopy(archived_counts)
    state["archived_jobs"] = sum(int(count) for count in archived_counts.values())
    state["project_id"] = project_id
    return state


def status(
    root: Path, job_id: str | None = None, *, project_id: str | None = None
) -> dict[str, Any]:
    """Return one job or hot queue state, including unadmitted submissions."""

    selected_project = (
        normalize_project_id(project_id) if project_id is not None else None
    )
    if job_id is not None:
        # An archived terminal job is final and has its own small record, so
        # finding it never requires decoding the hot snapshot.
        archived = find_archived_job(root, job_id)
        if archived is not None:
            if selected_project is not None and job_project(archived) != selected_project:
                raise KeyError(f"unknown job {job_id}")
            return archived
    state = load_state(root)
    if state is None:
        state = {
            "v": 1,
            "queue_id": queue_id(root),
            "last_seq": 0,
            "journal_generation": 0,
            "journal_offset": 0,
            "allocation": None,
            "nodes": {},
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
            "evacuation_history": {},
        }
    state.pop("report_acks", None)
    state.pop("report_ack_v", None)
    state.pop("drain_requested", None)
    allocation = state.get("allocation")
    if isinstance(allocation, dict):
        release = allocation.get("controller_release")
        allocation["controller_release"] = (
            release.strip()
            if isinstance(release, str) and release.strip()
            else "unknown"
        )
    if job_id is None:
        jobs = state["jobs"]
        for request_id, spec in list_requests(root, exclude=set(jobs)):
            jobs[request_id] = _submitted_from_spec(request_id, spec)
        if selected_project is not None:
            _scope_state(state, selected_project)
        return state
    job = state.get("jobs", {}).get(job_id)
    if job is not None:
        if selected_project is not None and job_project(job) != selected_project:
            raise KeyError(f"unknown job {job_id}")
        return job
    pending = dict(list_requests(root))
    if job_id in pending:
        job = _submitted_from_spec(job_id, pending[job_id])
        if selected_project is not None and job_project(job) != selected_project:
            raise KeyError(f"unknown job {job_id}")
        return job
    raise KeyError(f"unknown job {job_id}")


def _newest_task_attempt(
    root: Path,
    jobs: dict[str, dict[str, Any]],
    next_order: int,
    project_id: str,
    workflow_id: str,
    task_id: str,
) -> dict[str, Any] | None:
    """Return one workflow task's newest attempt, hot, pending or archived."""

    attempts = {
        job["id"]: job
        for job in jobs.values()
        if job_project(job) == project_id
        and job.get("workflow_id") == workflow_id
        and job.get("task_id") == task_id
    }
    for archived in list_archived_workflow(root, workflow_id, project_id=project_id):
        if archived.get("task_id") == task_id:
            attempts.setdefault(archived["id"], archived)
    # Pending attempts have no queue order yet; they are the newest.
    ordered = [
        job if type(job.get("queue_order")) is int else {**job, "queue_order": next_order + index}
        for index, job in enumerate(attempts.values())
    ]
    selected = select_task_attempts(ordered).get((project_id, workflow_id, task_id))
    return None if selected is None else attempts[selected["id"]]


def resolve_job_reference(
    root: Path, reference: str, *, project_id: str | None = None
) -> str:
    """Return the job ID that a job ID, task, request ID or job name names.

    ``reference`` is tried in order as a job ID; then as a workflow task
    ``WORKFLOW_ID/TASK_ID`` or a request ID, either of which names the task's
    newest attempt; then as a job name, unique among hot and pending jobs.
    ``project_id`` scopes the last two; without it every project with hot jobs
    is searched. Two different matches at one step raise ``ValueError`` naming
    them. A reference that matches nothing is returned unchanged, so callers
    report or await it exactly as an unknown job ID.
    """

    if not isinstance(reference, str) or not reference or reference.strip() != reference:
        raise ValueError("job reference must be a non-empty trimmed string")
    selected = normalize_project_id(project_id) if project_id is not None else None
    state = status(root)
    jobs: dict[str, dict[str, Any]] = state.get("jobs", {})
    if reference in jobs or find_archived_job(root, reference) is not None:
        return reference
    projects = (
        [selected]
        if selected is not None
        else sorted({DEFAULT_PROJECT, *(job_project(job) for job in jobs.values())})
    )
    next_order = int(state.get("next_queue_order", 0))
    matches: dict[str, dict[str, Any]] = {}

    for project in projects:
        for index, character in enumerate(reference):
            if character == "/" and 0 < index < len(reference) - 1:
                newest = _newest_task_attempt(
                    root, jobs, next_order, project, reference[:index], reference[index + 1 :]
                )
                if newest is not None:
                    matches[newest["id"]] = newest
        # A request ID names one attempt; a workflow task's resolves to the
        # task's newest attempt, so a retry is followed.
        job_id = create_job_id(reference, project_id=project)
        job = jobs.get(job_id) or find_archived_job(root, job_id)
        if job is None or job_project(job) != project:
            continue
        workflow_id, task_id = job.get("workflow_id"), job.get("task_id")
        if isinstance(workflow_id, str) and isinstance(task_id, str):
            job = (
                _newest_task_attempt(root, jobs, next_order, project, workflow_id, task_id)
                or job
            )
        matches[job["id"]] = job
    if not matches:
        matches = {
            job["id"]: job
            for job in jobs.values()
            if job.get("name") == reference
            and (selected is None or job_project(job) == selected)
        }
    if len(matches) > 1:
        named = ", ".join(
            f"{job['id']} ({job_project(job)}, {job.get('state')})"
            for job in sorted(matches.values(), key=lambda item: str(item["id"]))[:10]
        )
        raise ValueError(
            f"job reference {reference!r} matches {len(matches)} jobs: {named}; "
            "use a job ID"
        )
    return next(iter(matches), reference)


def _snapshot_cursor(root: Path) -> tuple[str, int, int, int]:
    compact = read_state_cursor(root)
    if compact is not None:
        return compact
    snapshot = load_state(root)
    if snapshot is None:
        return queue_id(root), 0, 0, 0
    identity = snapshot.get("queue_id")
    if not isinstance(identity, str) or not identity:
        raise StorageError("queue state has no valid identity")
    return (
        identity,
        int(snapshot.get("journal_generation", 0)),
        int(snapshot.get("last_seq", 0)),
        int(snapshot.get("journal_offset", 0)),
    )


def _event_project(event: dict[str, Any], snapshot: dict[str, Any]) -> str | None:
    """Return one job event's authoritative project; global events have none."""

    job_id = event.get("job_id")
    if not isinstance(job_id, str):
        event_project = event.get("project_id")
        if not isinstance(event_project, str) and isinstance(
            event.get("data"), dict
        ):
            event_project = event["data"].get("project_id")
        return event_project if isinstance(event_project, str) else None
    event_project = event.get("project_id")
    if isinstance(event_project, str):
        return event_project
    embedded = event.get("job")
    if isinstance(embedded, dict):
        return job_project(embedded)
    candidate = snapshot.get("jobs", {}).get(job_id)
    return job_project(candidate) if isinstance(candidate, dict) else DEFAULT_PROJECT


def _parse_cursor(
    cursor: str | int | None,
    current: tuple[str, int, int, int],
) -> tuple[int, int, int, bool]:
    """Parse one cursor against an already-read committed watermark."""

    def component(value: object) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid cursor") from exc
        if parsed < 0:
            raise ValueError("invalid cursor")
        return parsed

    identity, current_generation, current_sequence, current_offset = current
    if cursor is None:
        return current_generation, current_sequence, current_offset, False
    if isinstance(cursor, int):
        sequence = component(cursor)
        if current_generation:
            return current_generation, current_sequence, current_offset, True
        return current_generation, sequence, 0, False
    if ":" not in cursor:
        sequence = component(cursor)
        if current_generation:
            return current_generation, current_sequence, current_offset, True
        return current_generation, sequence, 0, False
    parts = cursor.split(":")
    if len(parts) == 2:
        cursor_queue, sequence = parts
        generation = 0
        offset = 0
    elif len(parts) == 3:  # v1 cursor, before journal generations.
        cursor_queue, sequence, offset = parts
        generation = 0
    elif len(parts) == 4:
        cursor_queue, generation, sequence, offset = parts
    else:
        raise ValueError("invalid cursor")
    parsed_generation = component(generation)
    parsed_sequence = component(sequence)
    parsed_offset = component(offset)
    if cursor_queue != identity or parsed_generation != current_generation:
        return current_generation, current_sequence, current_offset, True
    return current_generation, parsed_sequence, parsed_offset, False


def parse_cursor(root: Path, cursor: str | int | None) -> tuple[int, int, int, bool]:
    """Return generation, sequence, offset, and whether the cursor reset."""

    return _parse_cursor(cursor, _snapshot_cursor(root))


def _reset_reason(
    cursor: str | int | None, current: tuple[str, int, int, int]
) -> str | None:
    """Explain a valid-but-stale cursor without changing its opaque contract."""

    if cursor is None:
        return None
    if isinstance(cursor, int) or ":" not in cursor:
        return "journal_rotated" if current[1] else None
    parts = cursor.split(":")
    if parts[0] != current[0]:
        return "queue_replaced"
    generation = parts[1] if len(parts) == 4 else "0"
    return "journal_rotated" if int(generation) != current[1] else None


def observe(
    root: Path,
    *,
    after: str | int | None = None,
    wait_seconds: float = 0,
    include_output: bool = False,
    limit: int = 1000,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Return a queue snapshot and one non-consuming page after ``after``."""

    if limit <= 0:
        raise ValueError("limit must be positive")
    committed_cursor = _snapshot_cursor(root)
    identity = committed_cursor[0]
    generation, sequence, offset, reset = _parse_cursor(after, committed_cursor)
    reset_reason = _reset_reason(after, committed_cursor) if reset else None
    page_limit = min(limit, 64) if include_output else limit
    deadline = time.monotonic() + max(wait_seconds, 0)
    committed = committed_cursor[1:]
    start_sequence, start_offset = sequence, offset
    page, offset, more = read_event_page(
        root,
        after=sequence,
        offset=offset,
        limit=page_limit,
        end_offset=committed[2],
        generation=generation,
    )
    while True:
        if page or more or time.monotonic() >= deadline:
            break
        time.sleep(min(0.2, max(deadline - time.monotonic(), 0)))
        current_cursor = _snapshot_cursor(root)
        current_identity = current_cursor[0]
        current = current_cursor[1:]
        if current_identity != identity:
            identity = current_identity
            generation, sequence, offset = current
            committed = current
            start_sequence, start_offset = sequence, offset
            page, more, reset = [], False, True
            reset_reason = "queue_replaced"
            break
        if current == committed:
            continue
        if current[0] != generation:
            generation, sequence, offset = current
            committed = current
            start_sequence, start_offset = sequence, offset
            page, more, reset = [], False, True
            reset_reason = "journal_rotated"
            break
        committed = current
        page, offset, more = read_event_page(
            root,
            after=sequence,
            offset=offset,
            limit=page_limit,
            end_offset=committed[2],
            generation=generation,
        )

    next_sequence = max((int(item["seq"]) for item in page), default=sequence)
    selected_project = (
        normalize_project_id(project_id) if project_id is not None else None
    )
    snapshot = status(root)
    snapshot_identity = snapshot.get("queue_id")
    if not isinstance(snapshot_identity, str) or not snapshot_identity:
        raise StorageError("queue state has no valid identity")
    snapshot_generation = int(snapshot.get("journal_generation", 0))
    latest_sequence = int(snapshot.get("last_seq", 0))
    latest_offset = int(snapshot.get("journal_offset", 0))
    if reset:
        identity = snapshot_identity
        generation = snapshot_generation
        next_sequence = latest_sequence
        offset = latest_offset
        page = []
        more = False
    elif snapshot_identity != identity or snapshot_generation != generation:
        reset_reason = (
            "queue_replaced"
            if snapshot_identity != identity
            else "journal_rotated"
        )
        identity = snapshot_identity
        generation = snapshot_generation
        next_sequence = latest_sequence
        offset = latest_offset
        page = []
        more = False
        reset = True
    elif (latest_sequence, latest_offset) < (committed[1], committed[2]):
        # Shared-filesystem metadata can expose the sidecar before the state
        # inode. Never return events beyond the state image we actually read.
        page, offset, more = read_event_page(
            root,
            after=start_sequence,
            offset=start_offset,
            limit=page_limit,
            end_offset=latest_offset,
            generation=generation,
        )
        next_sequence = max(
            (int(item["seq"]) for item in page), default=start_sequence
        )
    elif (latest_sequence, latest_offset) > (committed[1], committed[2]):
        # The state replacement may be visible before its sidecar. Extend the
        # page from the compact marker's endpoint without replaying its prefix.
        remaining = page_limit - len(page)
        if remaining <= 0:
            more = True
        else:
            extra, offset, extra_more = read_event_page(
                root,
                after=next_sequence,
                offset=offset,
                limit=remaining,
                end_offset=latest_offset,
                generation=generation,
            )
            page.extend(extra)
            more = more or extra_more
            next_sequence = max(
                (int(item["seq"]) for item in page), default=next_sequence
            )
    visible: list[dict[str, Any]] = []
    for original in page:
        event_project = _event_project(original, snapshot)
        if (
            selected_project is not None
            and event_project is not None
            and event_project != selected_project
        ):
            continue
        event = copy.deepcopy(original)
        if event.get("kind") == "job.output" and include_output:
            data = event.get("data", {})
            data["text"] = read_output(
                root,
                str(data["log"]),
                int(data["offset"]),
                int(data["length"]),
            )
        visible.append(event)
    if selected_project is not None:
        _scope_state(snapshot, selected_project)
    cursor = f"{identity}:{generation}:{next_sequence}:{offset}"
    return {
        "snapshot": snapshot,
        "events": visible,
        "next_cursor": cursor,
        "latest_cursor": (
            f"{identity}:{snapshot_generation}:{latest_sequence}:{latest_offset}"
        ),
        "more": more,
        "reset": reset,
        **({"reset_reason": reset_reason} if reset_reason else {}),
    }


def wait_for_job(
    root: Path, job_id: str, *, timeout: float | None = None
) -> dict[str, Any]:
    """Block until one job is terminal, or raise ``TimeoutError``."""

    now = time.monotonic()
    deadline = None if timeout is None else now + timeout
    missing_deadline = now + 1
    while True:
        try:
            job = status(root, job_id)
        except KeyError:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                raise TimeoutError(f"timed out waiting for {job_id}") from None
            if now >= missing_deadline:
                raise
            time.sleep(0.2)
            continue
        if job["state"] in TERMINAL_JOB_STATES:
            return job
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for {job_id}")
        time.sleep(0.2)


def summary(
    root: Path, *, limit: int = 20, project_id: str | None = None
) -> dict[str, Any]:
    """Return a bounded allocation view, optionally for one project."""

    return build_summary(status(root), limit=limit, project_id=project_id)


def explain(
    root: Path, job_id: str, *, project_id: str | None = None
) -> dict[str, Any]:
    """Explain one job's state and dependency chain."""

    state = status(root)
    job = state["jobs"].get(job_id)
    if job is None:
        job = status(root, job_id, project_id=project_id)
        state["jobs"][job_id] = job
    elif project_id is not None and job_project(job) != normalize_project_id(project_id):
        raise KeyError(f"unknown job {job_id}")
    workflow_id = job.get("workflow_id")
    if isinstance(workflow_id, str):
        for archived in list_archived_workflow(
            root, workflow_id, project_id=job_project(job)
        ):
            state["jobs"].setdefault(archived["id"], archived)
    return explain_job(state, job_id)


def inspect_workflow(
    root: Path, workflow_id: str, *, project_id: str
) -> dict[str, Any]:
    """Return the compact task graph and attempts for one project workflow."""

    if not isinstance(workflow_id, str) or not workflow_id.strip():
        raise ValueError("workflow_id must be a non-empty string")
    if workflow_id != workflow_id.strip():
        raise ValueError("workflow_id must not have surrounding whitespace")
    selected_project = normalize_project_id(project_id)
    state = status(root)
    jobs = {
        job["id"]: job
        for job in state.get("jobs", {}).values()
        if isinstance(job, dict)
        and job_project(job) == selected_project
        and job.get("workflow_id") == workflow_id
    }
    for archived in list_archived_workflow(
        root, workflow_id, project_id=selected_project
    ):
        jobs.setdefault(archived["id"], archived)
    if not jobs:
        raise KeyError(f"unknown workflow {workflow_id}")

    attempts: dict[str, list[dict[str, Any]]] = {}
    for job in jobs.values():
        task_id = job.get("task_id")
        if isinstance(task_id, str):
            attempts.setdefault(task_id, []).append(job)
    # Pending retries do not have a controller queue order yet. Treat them as
    # newest for this read-only view without mutating the committed state.
    next_order = int(state.get("next_queue_order", 0))
    candidates = []
    for index, job in enumerate(jobs.values()):
        if type(job.get("queue_order")) is int:
            candidates.append(job)
        else:
            candidates.append({**job, "queue_order": next_order + index})
    selected = select_task_attempts(candidates)
    tasks = []
    for (candidate_project, candidate_workflow, task_id), job in selected.items():
        if (
            candidate_project != selected_project
            or candidate_workflow != workflow_id
        ):
            continue
        task_attempts = sorted(
            attempts.get(task_id, []),
            key=lambda item: (
                item.get("queue_order")
                if type(item.get("queue_order")) is int
                else -1,
                str(item.get("id") or ""),
            ),
        )
        tasks.append(
            {
                "task_id": task_id,
                "job_id": job["id"],
                "name": job.get("name"),
                "state": job.get("state"),
                "reason": job.get("reason"),
                "attempt": job.get("attempt"),
                "needs": copy.deepcopy(job.get("needs") or []),
                "wait_for": copy.deepcopy(job.get("wait_for") or []),
                "condition_satisfactions": copy.deepcopy(
                    job.get("condition_satisfactions") or []
                ),
                "blockers": copy.deepcopy(job.get("blockers") or []),
                "submitted_at": job.get("submitted_at"),
                "attempts": [
                    {
                        "job_id": candidate["id"],
                        "state": candidate.get("state"),
                        "reason": candidate.get("reason"),
                        "attempt": candidate.get("attempt"),
                    }
                    for candidate in task_attempts
                ],
                "queue_order": (
                    job.get("queue_order")
                    if type(job.get("queue_order")) is int
                    else -1
                ),
            }
        )
    tasks.sort(key=lambda task: (task["queue_order"], task["task_id"]))
    for task in tasks:
        task.pop("queue_order")
    return {
        "v": 1,
        "queue_id": state.get("queue_id"),
        "project_id": selected_project,
        "workflow_id": workflow_id,
        "task_count": len(tasks),
        "attempt_count": len(jobs),
        "tasks": tasks,
    }
