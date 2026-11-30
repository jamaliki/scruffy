"""Add explicitly listed Slurm holds to an existing Scruffy queue."""

from __future__ import annotations

import math
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .client import attach_lease, status, wait_for_command
from .leases import is_live, parse_time
from .models import normalize_project_id
from .slurm import live_steps, user_jobs


def _hold_ids(values: Sequence[str]) -> list[str]:
    if isinstance(values, (str, bytes)) or not values:
        raise ValueError("provide at least one Slurm hold ID")
    if any(
        not isinstance(i, str) or not i.isascii() or not i.isdecimal() or i.startswith("0")
        for i in values
    ):
        raise ValueError("hold IDs must be positive, numeric Slurm job IDs")
    return list(dict.fromkeys(values))


def _existing_holds(
    root: Path, ids: Sequence[str], project_id: str | None
) -> dict[str, dict[str, Any]]:
    state = status(root)
    allocation = state.get("allocation") or {}
    heartbeat = parse_time(allocation.get("heartbeat_at"))
    now = time.time()
    if (
        allocation.get("launcher") != "slurm"
        or allocation.get("state") != "running"
        or heartbeat is None
        or now - heartbeat > 60
        or state.get("draining")
        or state.get("launches_paused")
    ):
        raise ValueError("hold setup needs a live Slurm controller with launches enabled")
    result = {}
    primary = allocation.get("slurm_job_id")
    if primary in ids:
        result[primary] = {"slurm_job_id": primary, "state": "primary"}
    for lease in state.get("leases", {}).values():
        job_id = lease.get("slurm_job_id")
        if job_id not in ids or not is_live(lease):
            continue
        end_at = parse_time(lease.get("end_at"))
        if (
            lease.get("state") != "running"
            or lease.get("draining")
            or (end_at is not None and end_at <= now)
        ):
            raise ValueError(f"hold {job_id} is already managed but not accepting work")
        allowed = lease.get("projects")
        if project_id is not None and allowed is not None and project_id not in allowed:
            raise ValueError(f"hold {job_id} does not allow project {project_id}")
        result[job_id] = {
            "slurm_job_id": job_id,
            "lease_id": lease["lease_id"],
            "state": "already_attached",
        }
    return result


def _check_idle_holds(ids: Sequence[str]) -> None:
    if not ids:
        return
    try:
        jobs = {job.job_id: job for job in user_jobs()}
        for job_id in ids:
            job = jobs.get(job_id)
            if (
                job is None
                or job.state != "RUNNING"
                or not job.gpus
                or job.end_at is None
                or job.end_at <= time.time()
            ):
                raise ValueError(
                    f"hold {job_id} is not an owned, running GPU allocation with time left"
                )
            infrastructure = {f"{job_id}.batch", f"{job_id}.extern"}
            occupied = [
                step.step_id for step in live_steps(job_id) if step.step_id not in infrastructure
            ]
            if occupied:
                raise ValueError(f"hold {job_id} has active Slurm steps: {occupied!r}")
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        raise ValueError(f"could not verify idle Slurm holds: {exc}") from exc


def ensure_holds(
    root: Path,
    slurm_job_ids: Sequence[str],
    *,
    project_id: str | None = None,
    timeout: float = 60,
) -> list[dict[str, Any]]:
    """Attach dedicated idle holds; wait for the existing controller's receipts.

    No new Slurm allocations are requested. The step check cannot tell what's
    running inside a batch script. List only dedicated holds reserved for this
    queue. Existing attachments keep their caps and project scope. A failed
    attachment does not undo other successful attachments.
    """

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("hold wait timeout must be finite and positive")
    ids = _hold_ids(slurm_job_ids)
    project = normalize_project_id(project_id) if project_id is not None else None
    result = _existing_holds(root, ids, project)
    missing = [job_id for job_id in ids if job_id not in result]
    _check_idle_holds(missing)
    deadline = time.monotonic() + timeout
    for job_id in missing:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"timed out before attaching hold {job_id}")
        request = attach_lease(root, job_id)
        receipt = wait_for_command(root, request["request_id"], timeout=remaining)
        outcome = receipt.get("outcome") or {}
        if outcome.get("state") not in {"attached", "already_attached"}:
            raise ValueError(f"hold {job_id} was not attached: {outcome.get('reason')}")
        result[job_id] = {**outcome, "slurm_job_id": job_id}
    if missing:
        # A concurrent attachment can return an earlier lease with its own scope.
        current = _existing_holds(root, ids, project)
        if set(current) != set(ids):
            raise ValueError("a requested hold stopped accepting work during setup")
    return [result[job_id] for job_id in ids]
