"""Command-line interface for Scruffy."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from . import __version__
from .bulk import CANCELLABLE_STATES
from .client import (
    attach_lease,
    change_hold_placement,
    cancel_evacuation,
    cancel_job,
    cancel_jobs,
    check_pools,
    clear_gpu_quarantine,
    drain_queue,
    explain,
    leases,
    observe,
    preview_cancel_jobs,
    publish_event,
    quarantine_gpu,
    release_lease,
    reprobe_gpu,
    request_evacuation,
    resolve_job_reference,
    resume_queue,
    set_pools,
    status,
    submit_job,
    submit_workflow,
    summary,
    validate_workflow,
    wait_for_command,
    wait_for_evacuation,
    swap_holds,
    wait_for_job,
)
from .controller import run_controller
from .dashboard import run_dashboard
from .held_capacity import ensure_holds
from .lease_runtime import probe_pools
from .leases import load_lease_settings
from .models import (
    DEFAULT_PROJECT,
    TERMINAL_JOB_STATES,
    ResourceRequest,
    normalize_project_id,
)
from .protocol import EVENT_KINDS
from .slurm import (
    discover_slurm_allocation,
    discover_slurm_incarnation,
    load_inventory,
)
from .storage import StorageError, tail_window
from .submissions import workflow_submission
from .summary import (
    BLOCKED_VIEW_STATES,
    QUEUE_VIEW_STATES,
    RUNNING_VIEW_STATES,
    compact_job_page,
    gpu_view,
    inspect_gpu,
    resource_view,
)


def _json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def _root(arguments: argparse.Namespace) -> Path:
    value = arguments.root or os.environ.get("SCRUFFY_ROOT")
    if not value:
        raise ValueError("set --root or SCRUFFY_ROOT")
    return Path(value)


def _project(
    arguments: argparse.Namespace, *, default: str | None = None
) -> str | None:
    """Resolve an optional project selector from the CLI or environment."""

    value = getattr(arguments, "project", None)
    if value is None:
        value = os.environ.get("SCRUFFY_PROJECT")
    if value is None:
        value = default
    return normalize_project_id(value) if value is not None else None


def _environment(values: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"environment override must be KEY=VALUE: {value!r}")
        key, setting = value.split("=", 1)
        if not key:
            raise ValueError("environment key must not be empty")
        result[key] = setting
    return result


def _command(arguments: argparse.Namespace) -> list[str]:
    command = list(arguments.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        raise ValueError("submit requires a command after --")
    return command


def _node_names(values: list[str]) -> list[str] | None:
    """Flatten repeatable, comma-separated node options; empty means unset."""

    names = [name.strip() for value in values for name in value.split(",")]
    if any(not name for name in names):
        raise ValueError("node lists must not contain empty names")
    return names or None


def _needs(values: list[str]) -> list[dict[str, str]]:
    dependencies: list[dict[str, str]] = []
    for value in values:
        task_id, separator, condition = value.rpartition(":")
        if not separator:
            task_id, condition = value, "succeeded"
        elif condition not in {"succeeded", "terminal"}:
            raise ValueError(
                "dependency must be TASK_ID, TASK_ID:succeeded, or TASK_ID:terminal"
            )
        dependencies.append({"task_id": task_id, "condition": condition})
    return dependencies


def _artifact_conditions(values: list[str]) -> list[dict[str, str]]:
    conditions = []
    for value in values:
        task_id, separator, artifact_id = value.partition(":")
        if not separator or not task_id or not artifact_id:
            raise ValueError("artifact condition must be TASK_ID:ARTIFACT_ID")
        conditions.append(
            {"kind": "artifact", "task_id": task_id, "artifact_id": artifact_id}
        )
    return conditions


def _json_object(value: str, label: str) -> dict[str, Any]:
    try:
        result = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} must be valid JSON: {exc.msg}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"{label} must be a JSON object")
    return result


def _serve(arguments: argparse.Namespace) -> int:
    root = _root(arguments)
    controller_release = getattr(arguments, "controller_release", None)
    if controller_release is None:
        controller_release = os.environ.get("SCRUFFY_CONTROLLER_COMMIT")
    if controller_release is not None:
        if not isinstance(controller_release, str) or not controller_release.strip():
            raise ValueError("--release must be a non-empty string")
        controller_release = controller_release.strip()
    if arguments.drain_before_end_seconds < 0:
        raise ValueError("--drain-before-end-seconds must be non-negative")
    if arguments.evacuate_before_end_seconds < 0:
        raise ValueError("--evacuate-before-end-seconds must be non-negative")
    lease_settings = (
        load_lease_settings(Path(arguments.pools)) if arguments.pools else None
    )
    if arguments.hub:
        return _serve_hub(arguments, root, controller_release, lease_settings)
    slurm_job_id = arguments.slurm_job_id or os.environ.get("SLURM_JOB_ID")
    launcher = arguments.launcher
    if launcher == "auto":
        launcher = "slurm" if slurm_job_id else "local"
    if launcher == "slurm" and not slurm_job_id:
        raise ValueError("a Slurm job ID is required for the Slurm launcher")
    allocation_incarnation = None
    if arguments.inventory:
        inventory = tuple(load_inventory(Path(arguments.inventory)).values())
        if launcher == "slurm":
            allocation_incarnation = discover_slurm_incarnation(slurm_job_id or "")
    else:
        if launcher != "slurm":
            raise ValueError("--inventory is required outside a Slurm allocation")
        discovered, allocation_incarnation = discover_slurm_allocation(
            slurm_job_id=slurm_job_id,
            gpus_per_node=arguments.gpus_per_node,
            cpus_per_node=arguments.cpus_per_node,
            memory_gb_per_node=arguments.memory_gb_per_node,
        )
        inventory = tuple(discovered.values())
    if launcher == "local" and len(inventory) != 1:
        raise ValueError("the local launcher requires a one-node inventory")
    allocation_id = (
        arguments.allocation_id
        or slurm_job_id
        or f"local-{uuid.uuid4().hex[:12]}"
    )
    if launcher == "slurm" and allocation_id != slurm_job_id:
        raise ValueError("the Slurm allocation ID must equal its Slurm job ID")
    controller_options = {}
    if controller_release is not None:
        controller_options["controller_release"] = controller_release
    if getattr(arguments, "legacy_report_project", None):
        controller_options["legacy_report_projects"] = tuple(arguments.legacy_report_project)
    if arguments.evacuate_before_end_seconds:
        controller_options["evacuate_before_end_seconds"] = (
            arguments.evacuate_before_end_seconds
        )
    if lease_settings is not None:
        controller_options["lease_settings"] = lease_settings
    run_controller(
        root=root,
        inventory=inventory,
        launcher=launcher,
        allocation_id=allocation_id,
        slurm_job_id=slurm_job_id,
        allocation_incarnation=allocation_incarnation,
        poll_interval=arguments.poll_interval,
        cancel_grace=arguments.cancel_grace,
        start_paused=arguments.start_paused,
        drain_before_end_seconds=arguments.drain_before_end_seconds,
        gpu_health_mode=arguments.gpu_health,
        gpu_isolation=arguments.gpu_isolation,
        gpu_health_interval=arguments.gpu_health_interval,
        **controller_options,
    )
    return 0


def _serve_hub(
    arguments: argparse.Namespace,
    root: Path,
    controller_release: str | None,
    lease_settings: Any,
) -> int:
    """Run a controller that owns no allocation and places work on leases."""

    if arguments.launcher == "local":
        raise ValueError("--hub requires the Slurm launcher")
    if arguments.inventory or arguments.slurm_job_id:
        raise ValueError("--hub has no primary allocation; omit --inventory and --slurm-job-id")
    if arguments.evacuate_before_end_seconds:
        raise ValueError("--evacuate-before-end-seconds needs a primary allocation")
    controller_options: dict[str, Any] = {}
    if controller_release is not None:
        controller_options["controller_release"] = controller_release
    if getattr(arguments, "legacy_report_project", None):
        controller_options["legacy_report_projects"] = tuple(arguments.legacy_report_project)
    run_controller(
        root=root,
        inventory=(),
        launcher="slurm",
        allocation_id=arguments.allocation_id or "hub",
        slurm_job_id=None,
        allocation_incarnation=None,
        poll_interval=arguments.poll_interval,
        cancel_grace=arguments.cancel_grace,
        start_paused=arguments.start_paused,
        drain_before_end_seconds=arguments.drain_before_end_seconds,
        gpu_health_mode="off",
        gpu_isolation=arguments.gpu_isolation,
        gpu_health_interval=arguments.gpu_health_interval,
        lease_settings=lease_settings,
        **controller_options,
    )
    return 0


def _leases(arguments: argparse.Namespace) -> int:
    _json(leases(_root(arguments)))
    return 0


def _lease_outcome(arguments: argparse.Namespace, request: dict[str, Any], success: str) -> int:
    if not arguments.wait:
        _json(request)
        return 0
    receipt = wait_for_command(_root(arguments), request["request_id"], timeout=arguments.timeout)
    outcome = receipt.get("outcome") or {}
    _json({"request_id": request["request_id"], **outcome})
    return 0 if outcome.get("state") in {success, "already_attached", "ignored"} else 1


def _lease_attach(arguments: argparse.Namespace) -> int:
    request = attach_lease(
        _root(arguments),
        arguments.slurm_job_id,
        gpus_per_node=arguments.gpus_per_node,
        cpus_per_node=arguments.cpus_per_node,
        memory_gb_per_node=arguments.memory_gb_per_node,
        projects=arguments.project or None,
        request_id=arguments.request_id,
    )
    return _lease_outcome(arguments, request, "attached")


def _lease_release(arguments: argparse.Namespace) -> int:
    request = release_lease(
        _root(arguments), arguments.lease_id, request_id=arguments.request_id
    )
    return _lease_outcome(arguments, request, "releasing")


def _pools_check(arguments: argparse.Namespace) -> int:
    settings = load_lease_settings(Path(arguments.file))
    result = check_pools(_root(arguments), settings)
    if arguments.slurm:
        result["slurm"] = probe_pools(_root(arguments), settings)
    _json(result)
    return 0


def _pools_change(arguments: argparse.Namespace) -> int:
    file = getattr(arguments, "file", None)
    settings = load_lease_settings(Path(file)) if file is not None else None
    request = set_pools(_root(arguments), settings, request_id=arguments.request_id)
    return _lease_outcome(arguments, request, "pools_changed")


def _hold_placement(arguments: argparse.Namespace) -> int:
    request = change_hold_placement(
        _root(arguments), arguments.hold, draining=arguments.draining,
        request_id=arguments.request_id,
    )
    return _lease_outcome(arguments, request, "drained" if arguments.draining else "resumed")


def _lease_swap(arguments: argparse.Namespace) -> int:
    result = swap_holds(
        _root(arguments), arguments.source, arguments.destination,
        dry_run=arguments.dry_run, request_id=arguments.request_id,
    )
    if arguments.wait and not arguments.dry_run:
        result = wait_for_evacuation(
            _root(arguments), result["request_id"], timeout=arguments.timeout
        )
    _json(result)
    return 1 if result.get("state") in {"partial", "cancelled", "rejected", "blocked"} else 0


def _lease_ensure(arguments: argparse.Namespace) -> int:
    holds = ensure_holds(
        _root(arguments), arguments.hold, project_id=_project(arguments), timeout=arguments.timeout
    )
    _json({"holds": holds})
    return 0


def _submit(arguments: argparse.Namespace) -> int:
    command = _command(arguments)
    gpus = arguments.gpus_per_node
    if gpus is None:
        raise ValueError("--gpus-per-node is required; use 0 for CPU-only work")
    request = ResourceRequest(
        nodes=arguments.nodes,
        gpus_per_node=gpus,
        cpus_per_node=(
            (14 * gpus if gpus else 1)
            if arguments.cpus_per_node is None
            else arguments.cpus_per_node
        ),
        memory_gb_per_node=(
            (128 * gpus if gpus else 4)
            if arguments.memory_gb_per_node is None
            else arguments.memory_gb_per_node
        ),
        time_limit_seconds=arguments.time_limit_seconds,
        allowed_nodes=_node_names(arguments.allowed_nodes),
        exclude_nodes=_node_names(arguments.exclude_nodes),
    )
    result = submit_job(
        _root(arguments),
        argv=command,
        name=arguments.name or Path(command[0]).name,
        cwd=Path(arguments.cwd or os.getcwd()),
        environment=_environment(arguments.env),
        request=request,
        request_id=arguments.request_id,
        project_id=_project(arguments, default=DEFAULT_PROJECT) or DEFAULT_PROJECT,
        workflow_id=arguments.workflow_id,
        task_id=arguments.task_id,
        needs=_needs(arguments.needs),
        wait_for=_artifact_conditions(arguments.wait_for_artifact),
        priority=arguments.priority,
        inherit_slot=arguments.inherit_slot,
    )
    _json(result)
    return 0


def _workflow_file(arguments: argparse.Namespace) -> tuple[str, str, list[dict[str, Any]], str]:
    """Read the small JSON document shared by workflow validation and submit."""

    try:
        document = json.loads(Path(arguments.file).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"workflow file must contain valid JSON: {exc.msg}") from exc
    if not isinstance(document, dict):
        raise TypeError("workflow file must contain a JSON object")
    request_id = document.get("request_id")
    workflow_id = document.get("workflow_id")
    tasks = document.get("tasks")
    if not isinstance(request_id, str) or not isinstance(workflow_id, str):
        raise TypeError("workflow file requires string request_id and workflow_id")
    if not isinstance(tasks, list) or not all(isinstance(task, dict) for task in tasks):
        raise ValueError("workflow file tasks must be an array of objects")
    selected = _project(arguments, default=document.get("project_id") or DEFAULT_PROJECT)
    return request_id, workflow_id, tasks, selected or DEFAULT_PROJECT


def _validate_workflow(arguments: argparse.Namespace) -> int:
    request_id, workflow_id, tasks, project_id = _workflow_file(arguments)
    _json(
        validate_workflow(
            _root(arguments),
            request_id=request_id,
            workflow_id=workflow_id,
            tasks=tasks,
            project_id=project_id,
        )
    )
    return 0


def _submit_workflow(arguments: argparse.Namespace) -> int:
    request_id, workflow_id, tasks, project_id = _workflow_file(arguments)
    root = _root(arguments)
    fields = {
        "request_id": request_id,
        "workflow_id": workflow_id,
        "tasks": tasks,
        "project_id": project_id,
    }
    holds = None
    if arguments.hold:
        workflow_submission(**fields)
        holds = ensure_holds(
            root, arguments.hold, project_id=project_id, timeout=arguments.hold_timeout
        )
    result = submit_workflow(root, **fields)
    _json(result if holds is None else {**result, "holds": holds})
    return 0


def _job_reference(arguments: argparse.Namespace) -> str:
    """Resolve the command's job ID, task, request ID or job name."""

    return resolve_job_reference(
        _root(arguments), arguments.job_id, project_id=_project(arguments)
    )


def _status(arguments: argparse.Namespace) -> int:
    project_id = _project(arguments)
    _json(
        status(
            _root(arguments),
            None if arguments.job_id is None else _job_reference(arguments),
            project_id=project_id,
        )
    )
    return 0


def _summary(arguments: argparse.Namespace) -> int:
    _json(
        summary(
            _root(arguments), limit=arguments.limit, project_id=_project(arguments)
        )
    )
    return 0


def _job_list(arguments: argparse.Namespace) -> int:
    """Print one compact operational job view."""

    if arguments.offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if not 1 <= arguments.limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    project_id = _project(arguments)
    _json(
        compact_job_page(
            status(_root(arguments), project_id=project_id),
            states=arguments.job_states,
            offset=arguments.offset,
            limit=arguments.limit,
            project_id=project_id,
            include_elapsed=arguments.include_elapsed,
        )
    )
    return 0


def _resources(arguments: argparse.Namespace) -> int:
    """Print aggregate and per-node resource availability."""

    project_id = _project(arguments)
    _json(resource_view(status(_root(arguments), project_id=project_id)))
    return 0


def _gpus(arguments: argparse.Namespace) -> int:
    _json(gpu_view(status(_root(arguments), project_id=_project(arguments))))
    return 0


def _gpu(arguments: argparse.Namespace) -> int:
    _json(
        inspect_gpu(
            status(_root(arguments), project_id=_project(arguments)),
            arguments.node,
            arguments.slot,
        )
    )
    return 0


def _gpu_quarantine(arguments: argparse.Namespace) -> int:
    _json(
        quarantine_gpu(
            _root(arguments),
            arguments.node,
            arguments.uuid,
            reason=arguments.reason,
        )
    )
    return 0


def _gpu_clear(arguments: argparse.Namespace) -> int:
    _json(clear_gpu_quarantine(_root(arguments), arguments.node, arguments.uuid))
    return 0


def _gpu_reprobe(arguments: argparse.Namespace) -> int:
    _json(reprobe_gpu(_root(arguments), arguments.node, arguments.uuid))
    return 0


def _explain(arguments: argparse.Namespace) -> int:
    _json(
        explain(
            _root(arguments), arguments.job_id, project_id=_project(arguments)
        )
    )
    return 0


def _report(arguments: argparse.Namespace) -> int:
    job_id = arguments.job_id or os.environ.get("SCRUFFY_JOB_ID")
    if not job_id:
        raise ValueError("set --job-id or SCRUFFY_JOB_ID")
    _json(
        publish_event(
            _root(arguments),
            job_id=job_id,
            kind=arguments.kind,
            data=_json_object(arguments.data_json, "--data-json"),
            event_id=arguments.event_id,
            occurred_at=arguments.occurred_at,
            source=_environment(arguments.source),
        )
    )
    return 0


def _observe(arguments: argparse.Namespace) -> int:
    root = _root(arguments)
    wait_seconds = arguments.wait
    if wait_seconds is None:
        wait_seconds = 30 if arguments.follow else 0
    if not arguments.follow:
        _json(
            observe(
                root,
                after=arguments.after,
                wait_seconds=wait_seconds,
                include_output=arguments.output,
                limit=arguments.limit,
                project_id=_project(arguments),
            )
        )
        return 0

    cursor = arguments.after
    first = True
    while True:
        response = observe(
            root,
            after=cursor,
            wait_seconds=wait_seconds,
            include_output=arguments.output,
            limit=arguments.limit,
            project_id=_project(arguments),
        )
        if first or response["reset"]:
            print(
                json.dumps({"kind": "snapshot", "data": response["snapshot"]}),
                flush=True,
            )
            first = False
        for event in response["events"]:
            print(json.dumps(event, sort_keys=True), flush=True)
        cursor = response["next_cursor"]


def _logs(arguments: argparse.Namespace) -> int:
    root = _root(arguments)
    job_id = _job_reference(arguments)
    job = status(root, job_id)
    streams = [arguments.stream] if arguments.stream else ["stdout", "stderr"]
    positions: dict[str, int] = {}
    sources: dict[str, Path] = {}
    for stream_name in streams:
        relative_name = job.get(stream_name, f"jobs/{job_id}/{stream_name}.log")
        source = root.expanduser().resolve() / relative_name
        sources[stream_name] = source
        data, positions[stream_name] = tail_window(source, arguments.tail)
        if data:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
    if not arguments.follow:
        return 0

    def flush_new_output() -> None:
        for stream_name, source in sources.items():
            try:
                with source.open("rb") as handle:
                    handle.seek(positions[stream_name])
                    data = handle.read()
            except FileNotFoundError:
                continue
            positions[stream_name] += len(data)
            if data:
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()

    while True:
        flush_new_output()
        job = status(root, job_id)
        if job["state"] in TERMINAL_JOB_STATES:
            flush_new_output()
            return 0
        time.sleep(0.2)


def _wait(arguments: argparse.Namespace) -> int:
    job = wait_for_job(_root(arguments), _job_reference(arguments), timeout=arguments.timeout)
    _json(job)
    if job["state"] == "succeeded":
        return 0
    if job["state"] == "failed" and isinstance(job.get("exit_code"), int):
        return max(1, min(int(job["exit_code"]), 125))
    return 1


def _cancel(arguments: argparse.Namespace) -> int:
    _json(cancel_job(_root(arguments), _job_reference(arguments)))
    return 0


def _cancel_jobs(arguments: argparse.Namespace) -> int:
    if arguments.job_ids_file == "-":
        lines = sys.stdin.read().splitlines()
    elif arguments.job_ids_file:
        lines = Path(arguments.job_ids_file).read_text(encoding="utf-8").splitlines()
    else:
        lines = []
    job_ids = [*arguments.job_ids, *(line.strip() for line in lines if line.strip())]
    selector = {
        "job_ids": job_ids or None,
        "states": arguments.states or None,
        "project_id": _project(arguments),
        "workflow_id": arguments.workflow_id,
        "workflow_id_prefix": arguments.workflow_prefix,
        "request_id_prefix": arguments.request_prefix,
        "name_prefix": arguments.name_prefix,
        "submitted_before": arguments.submitted_before,
    }
    root = _root(arguments)
    if arguments.dry_run:
        _json(preview_cancel_jobs(root, **selector))
        return 0
    request = cancel_jobs(root, request_id=arguments.request_id, **selector)
    if not arguments.wait:
        _json(request)
        return 0
    receipt = wait_for_command(root, request["request_id"], timeout=arguments.timeout)
    outcome = receipt.get("outcome") or {}
    _json({"request_id": request["request_id"], **outcome})
    return 0 if outcome.get("state") == "completed" else 1


def _drain(arguments: argparse.Namespace) -> int:
    _json(drain_queue(_root(arguments)))
    return 0


def _resume(arguments: argparse.Namespace) -> int:
    _json(resume_queue(_root(arguments)))
    return 0


def _evacuate(arguments: argparse.Namespace) -> int:
    project_id = _project(arguments) if arguments.project is not None else None
    request_id = arguments.request_id or f"evacuate-{uuid.uuid4().hex}"
    if arguments.request_id is None:
        # Make the id visible before the command reaches the controller. This
        # is the operator's recovery handle if the client or controller dies.
        print(request_id, flush=True)
    request = request_evacuation(
        _root(arguments),
        job_id=arguments.job_id,
        project_id=project_id,
        workflow_id=arguments.workflow_id,
        request_id=request_id,
        resume_after=arguments.resume_after,
        after_task=arguments.after_task,
        after_artifact=arguments.after_artifact,
        retry_on_hold=arguments.retry_on_hold,
        source_hold=arguments.hold,
    )
    if not arguments.wait:
        _json(request)
        return 0
    result = wait_for_evacuation(
        _root(arguments), request["request_id"], timeout=arguments.timeout
    )
    _json(result)
    return 0 if result.get("state") == "complete" else 1


def _evacuate_cancel(arguments: argparse.Namespace) -> int:
    _json(
        cancel_evacuation(
            _root(arguments),
            arguments.request_id,
            cancel_request_id=arguments.cancel_request_id,
            resume=arguments.resume,
        )
    )
    return 0


def _dashboard(arguments: argparse.Namespace) -> int:
    run_dashboard(
        str(_root(arguments)),
        port=arguments.port,
        connect_command=arguments.connect_command,
        remote_command=arguments.remote_command,
        open_browser=not arguments.no_open,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the public CLI and its concise operational help."""

    parser = argparse.ArgumentParser(
        prog="scruffy",
        description="A small GPU queue inside a multi-node Slurm allocation.",
    )
    parser.add_argument("--root", help="shared queue directory (or SCRUFFY_ROOT)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="subcommand", required=True)

    serve = commands.add_parser(
        "serve",
        help="run the allocation controller",
        description="Run the single controller for an allocation.",
    )
    serve.add_argument("--inventory", help="explicit JSON inventory file")
    serve.add_argument(
        "--launcher",
        choices=("auto", "local", "slurm"),
        default="auto",
        help="worker launcher (default: auto)",
    )
    serve.add_argument("--allocation-id", help="controller allocation identity")
    serve.add_argument(
        "--release",
        dest="controller_release",
        help="controller release/commit attestation (or SCRUFFY_CONTROLLER_COMMIT)",
    )
    serve.add_argument("--slurm-job-id", help="outer Slurm allocation job ID")
    serve.add_argument(
        "--hub",
        action="store_true",
        help=(
            "own no allocation: place work only on attached allocations and "
            "elastic leases (allocation ID defaults to 'hub')"
        ),
    )
    serve.add_argument(
        "--pools",
        metavar="FILE",
        help="JSON lease-pool file enabling elastic leases submitted with sbatch "
        "(change it later with 'scruffy pools set')",
    )
    serve.add_argument(
        "--gpus-per-node",
        type=int,
        help="optional managed GPU cap per node (default: allocation)",
    )
    serve.add_argument(
        "--cpus-per-node",
        type=int,
        help="optional managed CPU cap per node (default: allocation)",
    )
    serve.add_argument(
        "--memory-gb-per-node",
        type=int,
        help="optional managed memory cap per node (default: allocation)",
    )
    serve.add_argument(
        "--poll-interval",
        type=float,
        default=0.2,
        help="controller poll seconds (default: 0.2)",
    )
    serve.add_argument(
        "--cancel-grace",
        type=float,
        default=30,
        help="local seconds before SIGKILL; Slurm uses scancel (default: 30)",
    )
    serve.add_argument(
        "--start-paused",
        action="store_true",
        help="recover state but require an explicit resume before launching jobs",
    )
    serve.add_argument(
        "--drain-before-end-seconds",
        type=float,
        default=900,
        help=(
            "stop new launches this many seconds before the allocation ends "
            "(default: 900; 0 disables)"
        ),
    )
    serve.add_argument(
        "--evacuate-before-end-seconds",
        type=float,
        default=0,
        help="start policy-based evacuation this many seconds before deadline (default: 0)",
    )
    serve.add_argument(
        "--gpu-health",
        choices=("off", "observe", "enforce"),
        default="observe",
        help="GPU monitor policy (default: observe)",
    )
    serve.add_argument(
        "--gpu-health-interval",
        type=float,
        default=10,
        help="seconds between CUDA/thermal probes (default: 10)",
    )
    serve.add_argument(
        "--legacy-report-project", action="append", default=[], metavar="PROJECT",
        help="trust unsigned legacy-client reports in this project only (repeatable)",
    )
    serve.add_argument(
        "--gpu-isolation",
        choices=("gpu", "node"),
        default="gpu",
        help=(
            "quarantine one GPU when exact Slurm binding is available; use node "
            "as the conservative fallback (default: gpu)"
        ),
    )
    serve.set_defaults(handler=_serve)

    submit = commands.add_parser(
        "submit",
        help="enqueue without waiting for resources",
        description=(
            "Durably enqueue COMMAND and return immediately. Put COMMAND after --."
        ),
    )
    submit.add_argument("--name", help="display name; defaults to command name")
    submit.add_argument(
        "--nodes",
        type=int,
        default=1,
        help="nodes requested atomically (default: 1)",
    )
    submit.add_argument(
        "--gpus-per-node",
        type=int,
        help="GPUs required on every node; use 0 explicitly for CPU-only work",
    )
    submit.add_argument(
        "--cpus-per-node", type=int, help="default: 14 times --gpus-per-node"
    )
    submit.add_argument(
        "--memory-gb-per-node",
        type=int,
        help="default: 128 times --gpus-per-node, or 4 for a CPU-only job",
    )
    submit.add_argument(
        "--time-limit-seconds",
        type=int,
        help="fail the job after this many execution seconds",
    )
    submit.add_argument(
        "--allowed-nodes",
        action="append",
        default=[],
        metavar="NODE[,NODE...]",
        help="place only on these nodes (repeatable or comma-separated)",
    )
    submit.add_argument(
        "--exclude-nodes",
        action="append",
        default=[],
        metavar="NODE[,NODE...]",
        help="never place on these nodes (repeatable or comma-separated)",
    )
    submit.add_argument(
        "--priority",
        type=int,
        default=0,
        help=(
            "-1000..1000; higher is placed first, before project fair share "
            "and FIFO order (default: 0)"
        ),
    )
    submit.add_argument("--cwd", help="worker directory; defaults to current directory")
    submit.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="worker override",
    )
    submit.add_argument("--project", help="project namespace (or SCRUFFY_PROJECT)")
    submit.add_argument("--request-id", help="idempotency key within the project")
    submit.add_argument("--workflow-id", help="workflow namespace for this task")
    submit.add_argument("--task-id", help="task name without ':'")
    submit.add_argument(
        "--needs",
        action="append",
        default=[],
        metavar="TASK[:CONDITION]",
        help="dependency condition: succeeded (default) or terminal",
    )
    submit.add_argument(
        "--wait-for-artifact",
        action="append",
        default=[],
        metavar="TASK:ARTIFACT_ID",
        help="block until a workflow task publishes an immutable artifact",
    )
    submit.add_argument(
        "--inherit-slot",
        action="store_true",
        help=(
            "with --needs: when the last needed task finishes, place this task "
            "first on the nodes it freed, if it fits there"
        ),
    )
    submit.add_argument("command", nargs=argparse.REMAINDER, help="argv to execute")
    submit.set_defaults(handler=_submit)

    for command_name, help_text, handler in (
        (
            "validate-workflow",
            "preflight a complete workflow JSON document without submitting it",
            _validate_workflow,
        ),
        (
            "submit-workflow",
            "atomically enqueue a complete workflow JSON document",
            _submit_workflow,
        ),
    ):
        workflow_command = commands.add_parser(command_name, help=help_text)
        workflow_command.add_argument("file", help="workflow JSON document")
        workflow_command.add_argument(
            "--project",
            help="override project_id in the document (or SCRUFFY_PROJECT)",
        )
        if command_name == "submit-workflow":
            workflow_command.add_argument(
                "--hold", action="append", default=[], metavar="SLURM_JOB_ID",
                help="ensure this dedicated Slurm hold is attached first (repeatable)",
            )
            workflow_command.add_argument(
                "--hold-timeout", type=float, default=60,
                help="seconds to wait for hold attachment receipts (default: 60)",
            )
        workflow_command.set_defaults(handler=handler)

    show = commands.add_parser("status", help="show the queue or one job")
    show.add_argument(
        "job_id",
        nargs="?",
        help="job ID, request ID, WORKFLOW_ID/TASK_ID (newest attempt) or unique job name; omit for the complete queue",
    )
    show.add_argument("--project", help="show only this project")
    show.set_defaults(handler=_status)

    summary_parser = commands.add_parser(
        "summary",
        help="show a bounded allocation view for humans and agents",
    )
    summary_parser.add_argument(
        "--limit", type=int, default=20, help="jobs per section (default: 20)"
    )
    summary_parser.add_argument("--project", help="show only this project")
    summary_parser.set_defaults(handler=_summary)

    job_views = (
        (
            "queue",
            "list jobs waiting for admission or resources",
            QUEUE_VIEW_STATES,
            False,
        ),
        (
            "running",
            "list jobs currently holding resources",
            RUNNING_VIEW_STATES,
            True,
        ),
        (
            "blocked",
            "list jobs waiting on workflow dependencies",
            BLOCKED_VIEW_STATES,
            False,
        ),
    )
    for name, help_text, states, include_elapsed in job_views:
        job_list = commands.add_parser(name, help=help_text)
        job_list.add_argument("--project", help="show only this project")
        job_list.add_argument("--offset", type=int, default=0)
        job_list.add_argument("--limit", type=int, default=50)
        job_list.set_defaults(
            handler=_job_list,
            job_states=states,
            include_elapsed=include_elapsed,
        )

    resources = commands.add_parser(
        "resources", help="show per-node GPU, CPU, and memory availability"
    )
    resources.add_argument(
        "--project",
        help="label the project scope; availability remains allocation-wide",
    )
    resources.set_defaults(handler=_resources)

    leases_parser = commands.add_parser(
        "leases", help="show attached and elastic leases, pool backoff, and lease capacity"
    )
    leases_parser.set_defaults(handler=_leases)

    pools = commands.add_parser(
        "pools", help="check, set or turn off the elastic pools of a running controller"
    )
    pool_commands = pools.add_subparsers(dest="pools_command", required=True)
    pools_check = pool_commands.add_parser(
        "check", help="show which waiting jobs a pools file could take; changes nothing"
    )
    pools_check.add_argument("file", help="pools file")
    pools_check.add_argument(
        "--slurm",
        action="store_true",
        help="also ask 'sbatch --test-only' about each pool; submits nothing",
    )
    pools_check.set_defaults(handler=_pools_check)
    for name, help_text in (
        ("set", "use this pools file from now on, without a restart"),
        ("off", "request no more leases; running leases drain and go back to Slurm"),
    ):
        operation = pool_commands.add_parser(name, help=help_text)
        if name == "set":
            operation.add_argument("file", help="pools file")
        operation.add_argument("--request-id", help="stable retry identity")
        operation.add_argument("--wait", action="store_true", help="wait for the outcome")
        operation.add_argument("--timeout", type=float, help="bound --wait in seconds")
        operation.set_defaults(handler=_pools_change)

    lease = commands.add_parser("lease", help="attach or release other allocations")
    lease_commands = lease.add_subparsers(dest="lease_command", required=True)
    lease_attach = lease_commands.add_parser(
        "attach",
        help="place queued work on another allocation you already hold",
        description=(
            "Attach a running Slurm allocation as extra capacity. Scruffy never "
            "cancels it; 'lease release' only stops placement."
        ),
    )
    lease_attach.add_argument("slurm_job_id", help="running Slurm job ID")
    lease_attach.add_argument("--gpus-per-node", type=int, help="managed GPU cap per node")
    lease_attach.add_argument("--cpus-per-node", type=int, help="managed CPU cap per node")
    lease_attach.add_argument(
        "--memory-gb-per-node", type=int, help="managed memory cap per node"
    )
    lease_attach.add_argument(
        "--project",
        action="append",
        default=[],
        help="allow only this project on the lease (repeatable; default: all)",
    )
    lease_attach.add_argument("--request-id", help="stable retry identity")
    lease_attach.add_argument("--wait", action="store_true", help="wait for the outcome")
    lease_attach.add_argument("--timeout", type=float, help="bound --wait in seconds")
    lease_attach.set_defaults(handler=_lease_attach)
    lease_ensure = lease_commands.add_parser(
        "ensure", help="attach one or more dedicated Slurm holds and wait for confirmation"
    )
    lease_ensure.add_argument("hold", nargs="+", metavar="SLURM_JOB_ID")
    lease_ensure.add_argument("--timeout", type=float, default=60, help="receipt wait in seconds")
    lease_ensure.add_argument("--project", help="check existing hold scope for this project")
    lease_ensure.set_defaults(handler=_lease_ensure)
    lease_release = lease_commands.add_parser(
        "release",
        help="stop placing work on a lease and give it back when idle",
        description=(
            "Running jobs finish first. An elastic lease is then cancelled in "
            "Slurm; an attached allocation is only detached."
        ),
    )
    lease_release.add_argument("lease_id", help="lease ID or its Slurm job ID")
    lease_release.add_argument("--request-id", help="stable retry identity")
    lease_release.add_argument("--wait", action="store_true", help="wait for the outcome")
    lease_release.add_argument("--timeout", type=float, help="bound --wait in seconds")
    lease_release.set_defaults(handler=_lease_release)
    for name, draining in (("drain", True), ("resume", False)):
        operation = lease_commands.add_parser(name, help=f"{name} placement on one hold")
        operation.add_argument("hold", help="primary, lease ID, or Slurm job ID")
        operation.add_argument("--request-id", help="stable retry identity")
        operation.add_argument("--wait", action="store_true")
        operation.add_argument("--timeout", type=float)
        operation.set_defaults(handler=_hold_placement, draining=draining)
    swap = lease_commands.add_parser("swap", help="move work to a replacement hold")
    swap.add_argument("source", help="primary, lease ID, or Slurm job ID")
    swap.add_argument("destination", metavar="SLURM_JOB_ID")
    swap.add_argument("--request-id", help="stable retry identity")
    swap_mode = swap.add_mutually_exclusive_group()
    swap_mode.add_argument("--dry-run", action="store_true", help="show the plan without changing the queue")
    swap_mode.add_argument("--wait", action="store_true", help="wait for retries and source detachment")
    swap.add_argument("--timeout", type=float, default=900, help="bound --wait in seconds")
    swap.set_defaults(handler=_lease_swap)

    gpus = commands.add_parser(
        "gpus", help="list GPU health, identity, and scheduler state"
    )
    gpus.set_defaults(handler=_gpus)

    gpu = commands.add_parser("gpu", help="inspect one node-local GPU slot")
    gpu.add_argument("node")
    gpu.add_argument("slot", type=int)
    gpu.set_defaults(handler=_gpu)

    quarantine = commands.add_parser(
        "gpu-quarantine", help="stop a known physical GPU from future placement"
    )
    quarantine.add_argument("node")
    quarantine.add_argument("uuid")
    quarantine.add_argument("--reason")
    quarantine.set_defaults(handler=_gpu_quarantine)

    clear_gpu = commands.add_parser(
        "gpu-clear", help="clear a known physical GPU's sticky quarantine"
    )
    clear_gpu.add_argument("node")
    clear_gpu.add_argument("uuid")
    clear_gpu.set_defaults(handler=_gpu_clear)

    reprobe = commands.add_parser(
        "gpu-reprobe",
        help="revalidate a recent clean sample and release an automatic quarantine",
    )
    reprobe.add_argument("node")
    reprobe.add_argument("uuid")
    reprobe.set_defaults(handler=_gpu_reprobe)

    explain_parser = commands.add_parser(
        "explain",
        help="explain one job and its dependency states",
    )
    explain_parser.add_argument("job_id", help="job to explain")
    explain_parser.add_argument("--project", help="require this job's project")
    explain_parser.set_defaults(handler=_explain)

    report = commands.add_parser("report", help="publish a semantic workload event")
    report.add_argument("kind", choices=sorted(EVENT_KINDS))
    report.add_argument("--job-id", help="defaults to SCRUFFY_JOB_ID")
    report.add_argument("--event-id", help="stable producer idempotency key")
    report.add_argument("--occurred-at", help="ISO 8601 producer timestamp")
    report.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="producer metadata",
    )
    report.add_argument(
        "--data-json",
        default="{}",
        metavar="OBJECT",
        help="bounded event payload (default: {})",
    )
    report.set_defaults(handler=_report)

    observe_parser = commands.add_parser(
        "observe",
        help="read or follow the shared allocation event stream",
        description=(
            "Return a snapshot and one event page. Without --after, start at the "
            "committed tail. --follow emits snapshot/event JSON lines continuously."
        ),
    )
    observe_parser.add_argument(
        "--after", help="opaque cursor returned by a prior call"
    )
    observe_parser.add_argument(
        "--wait",
        type=float,
        help="long-poll seconds; defaults to 0, or 30 with --follow",
    )
    observe_parser.add_argument(
        "--limit", type=int, default=1000, help="events per page (default: 1000)"
    )
    observe_parser.add_argument(
        "--output", action="store_true", help="expand job.output references into text"
    )
    observe_parser.add_argument(
        "--follow",
        action="store_true",
        help="emit snapshot/event JSON lines continuously",
    )
    observe_parser.add_argument("--project", help="emit only this project's jobs")
    observe_parser.set_defaults(handler=_observe)

    logs = commands.add_parser("logs", help="read a job's raw output")
    logs.add_argument("job_id", help="job ID, request ID, WORKFLOW_ID/TASK_ID (newest attempt) or unique job name")
    logs.add_argument("--project", help="resolve references in this project (or SCRUFFY_PROJECT)")
    logs.add_argument(
        "--stream", choices=("stdout", "stderr"), help="select one stream"
    )
    logs.add_argument(
        "--tail", type=int, default=200, help="final lines per stream (default: 200)"
    )
    logs.add_argument(
        "--follow", action="store_true", help="follow until the job is terminal"
    )
    logs.set_defaults(handler=_logs)

    wait = commands.add_parser("wait", help="wait for one terminal job state")
    wait.add_argument("job_id", help="job ID, request ID, WORKFLOW_ID/TASK_ID (newest attempt) or unique job name")
    wait.add_argument("--project", help="resolve references in this project (or SCRUFFY_PROJECT)")
    wait.add_argument("--timeout", type=float, help="maximum seconds to wait")
    wait.set_defaults(handler=_wait)

    cancel = commands.add_parser("cancel", help="asynchronously request cancellation")
    cancel.add_argument("job_id", help="job ID, request ID, WORKFLOW_ID/TASK_ID (newest attempt) or unique job name")
    cancel.add_argument(
        "--project", help="resolve references in this project (or SCRUFFY_PROJECT)"
    )
    cancel.set_defaults(handler=_cancel)

    cancel_many = commands.add_parser(
        "cancel-jobs",
        help="cancel many jobs with one command, by ID list or filter",
        description=(
            "Cancel explicit JOB_IDs and/or every job matching all filters with "
            "one idempotent command. Filters require at least one --state. "
            "SCRUFFY_PROJECT scopes the selection like --project. The "
            "controller applies it over as many ticks as needed and records "
            "one summary outcome."
        ),
    )
    cancel_many.add_argument("job_ids", nargs="*", metavar="JOB_ID", help="jobs to cancel")
    cancel_many.add_argument(
        "--job-ids-file", metavar="FILE", help="newline-separated job IDs ('-' for stdin)"
    )
    cancel_many.add_argument(
        "--state",
        dest="states",
        action="append",
        default=[],
        choices=sorted(CANCELLABLE_STATES),
        help="match this state (repeatable)",
    )
    cancel_many.add_argument("--project", help="match this project (or SCRUFFY_PROJECT)")
    cancel_many.add_argument("--workflow-id", help="match this exact workflow ID")
    cancel_many.add_argument("--workflow-prefix", help="match workflow IDs with this prefix")
    cancel_many.add_argument("--request-prefix", help="match request IDs with this prefix")
    cancel_many.add_argument("--name-prefix", help="match job names with this prefix")
    cancel_many.add_argument(
        "--submitted-before", metavar="ISO8601", help="match jobs submitted before this time"
    )
    cancel_many.add_argument("--request-id", help="stable idempotency key for retries")
    cancel_many.add_argument(
        "--dry-run", action="store_true", help="report matches without cancelling"
    )
    cancel_many.add_argument(
        "--wait", action="store_true", help="wait for the summary outcome"
    )
    cancel_many.add_argument("--timeout", type=float, help="bound --wait in seconds")
    cancel_many.set_defaults(handler=_cancel_jobs)

    drain = commands.add_parser(
        "drain",
        help="disable launches for the current allocation",
        description=(
            "Disable new launches until the allocation is replaced; running "
            "jobs continue and controller restarts preserve the drain."
        ),
    )
    drain.set_defaults(handler=_drain)

    resume = commands.add_parser(
        "resume",
        help="resume launches after controller recovery",
        description=(
            "Clear a controller-recovery launch pause. This does not override "
            "an allocation drain."
        ),
    )
    resume.set_defaults(handler=_resume)

    evacuate = commands.add_parser(
        "evacuate",
        help="checkpoint and recover selected running jobs",
        description="Signal policy-enabled jobs once and track bounded evacuation outcomes.",
    )
    scope = evacuate.add_mutually_exclusive_group()
    scope.add_argument("--job", dest="job_id", help="select one running job")
    scope.add_argument("--project", help="select a project")
    evacuate.add_argument("--hold", help="drain and evacuate only this hold")
    evacuate.add_argument("--workflow", dest="workflow_id", help="select one workflow within --project")
    evacuate.add_argument("--after-task", help="arm until this workflow task publishes the exact artifact")
    evacuate.add_argument("--after-artifact", help="arm until this exact artifact ID is published")
    evacuate.add_argument(
        "--retry-on-hold",
        metavar="SLURM_JOB_ID",
        help="with --job or --hold, restrict retries to a running attached hold",
    )
    evacuate.add_argument("--request-id", help="stable evacuation idempotency key")
    evacuate.add_argument("--wait", action="store_true", help="wait for complete or partial outcome")
    evacuate.add_argument("--timeout", type=float, help="bound --wait in seconds")
    evacuate.add_argument(
        "--resume-after",
        action="store_true",
        help="clear the drain only when every selected target completes or retries",
    )
    evacuate.set_defaults(handler=_evacuate)

    evacuate_cancel = commands.add_parser(
        "evacuate-cancel",
        help="cancel an in-progress evacuation without signalling jobs",
        description=(
            "Cancel a known evacuation. Running jobs are left unchanged and "
            "--resume is required to clear an existing drain."
        ),
    )
    evacuate_cancel.add_argument(
        "--request-id", required=True, help="original evacuation request ID"
    )
    evacuate_cancel.add_argument(
        "--cancel-request-id", required=True, help="stable cancellation idempotency key"
    )
    evacuate_cancel.add_argument(
        "--resume", action="store_true", help="clear the evacuation drain"
    )
    evacuate_cancel.set_defaults(handler=_evacuate_cancel)

    dashboard = commands.add_parser(
        "dashboard",
        help="open the read-only allocation dashboard",
        description="Serve a read-only Scruffy dashboard on 127.0.0.1.",
    )
    dashboard.add_argument(
        "--port", type=int, default=8765, help="local port (default: 8765)"
    )
    dashboard.add_argument(
        "--connect-command",
        help="invoke each read through this connector, such as tokyo-ssh",
    )
    dashboard.add_argument(
        "--remote-command",
        help="remote scruffy-mcp command used with --connect-command",
    )
    dashboard.add_argument(
        "--no-open", action="store_true", help="do not open a browser"
    )
    dashboard.set_defaults(handler=_dashboard)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the Scruffy command-line client."""

    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        return int(arguments.handler(arguments))
    except KeyboardInterrupt:
        return 130
    except (
        KeyError,
        OSError,
        StorageError,
        subprocess.SubprocessError,
        TimeoutError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"scruffy: {exc}", file=sys.stderr)
        return 2
