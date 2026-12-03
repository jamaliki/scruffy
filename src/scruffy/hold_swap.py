"""Preview source work and check whether all retries fit one destination."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .health import quarantined_nodes
from .leases import HOLD_STEP_MARGIN_SECONDS, find_hold, lease_inventory, lease_placement_reason, parse_time
from .models import ACTIVE_JOB_STATES, QueuedJob, ResourceRequest, is_system_job, job_project
from .scheduler import choose_first_fitting_job
from .state import active_assignments, job_lease_id

_PLACING = {"requested", "signalling", "waiting", "placing"}


def swap_reserved_jobs(state: dict[str, Any], lease_id: str | None) -> set[str] | None:
    operation = state.get("evacuation") or {}
    if not operation.get("swap") or operation.get("retry_lease_id") != lease_id:
        return None
    phase = operation.get("state")
    if phase not in _PLACING:
        return None
    targets = operation.get("targets") or {}
    retries = {t["successor_job_id"] for t in targets.values() if t.get("successor_job_id")}
    if phase == "placing" and all(
        (state["jobs"].get(job_id) or {}).get("state") not in {"queued", "starting", "blocked"}
        for job_id in retries
    ):
        return None
    return retries


def swap_retry_request(state, job, lease_id, request: ResourceRequest) -> ResourceRequest:
    operation = state.get("evacuation") or {}
    if (
        not operation.get("swap") or operation.get("retry_lease_id") != lease_id
        or operation.get("state") not in _PLACING
    ):
        return request
    predecessor = job.get("predecessor_job_id")
    target = operation["targets"].get(predecessor) or {}
    if target.get("successor_job_id") != job["id"]:
        return request
    nodes = operation["plan"]["retry_nodes"][predecessor]
    return replace(request, allowed_nodes=tuple(nodes))


def active_source_hold(state: dict[str, Any], selector: str) -> dict[str, Any]:
    hold = find_hold(state, selector)
    if (
        hold is None or hold.get("state") in {"ended", "releasing", "stopped", "controller_stopped"}
        or ("lease_id" in hold and hold.get("state") != "running")
    ):
        raise ValueError("source hold is not active")
    return hold


def swap_plan(
    state: dict[str, Any], source: str, destination: str, now: float, *, settings=None,
) -> dict[str, Any]:
    old = active_source_hold(state, source)
    new = find_hold(state, destination)
    if old is new:
        raise ValueError("source and destination must be different holds")
    if "lease_id" in old and old.get("kind") != "attached":
        raise ValueError("lease swap requires a primary or attached source")
    if new is not None and new.get("kind") != "attached":
        raise ValueError("destination must be an attached hold")
    end = parse_time(old.get("end_at") or old.get("deadline_at"))
    if end is not None and end <= now:
        raise ValueError("source hold expired before the swap")
    jobs = state.get("jobs", {})
    moves, finishes, starting = [], [], []
    for job in jobs.values():
        if (
            job.get("state") not in ACTIVE_JOB_STATES or is_system_job(job)
            or job_lease_id(job) != old.get("lease_id")
        ):
            continue
        policy = job.get("recovery") or {}
        deadline = parse_time(job.get("deadline_at"))
        eligible = (
            "evacuated" in policy.get("retry_on", [])
            and job.get("attempt", 1) < policy.get("max_attempts", 1)
            and bool(policy.get("evacuation"))
        )
        if job["state"] == "starting":
            starting.append(job["id"])
        elif job["state"] != "running" or not eligible or (
            end is not None and deadline is not None and deadline + HOLD_STEP_MARGIN_SECONDS <= end
        ):
            finishes.append(job["id"])
        else:
            moves.append(job["id"])
    plan = {
        "source_hold": old.get("slurm_job_id") or old.get("id"),
        "source_lease_id": old.get("lease_id"),
        "destination_hold": destination,
        "retry_lease_id": new.get("lease_id") if new else None,
        "move": moves, "finish_on_source": finishes, "starting": starting,
    }
    if new is None or new.get("state") in {"requested", "pending", "ended"}:
        return {**plan, "state": "awaiting_hold"}
    if new.get("draining") or new.get("state") != "running":
        return {**plan, "state": "blocked", "reason": "destination_not_placeable"}
    nodes, blockers = plan_retry_placements(state, new, [jobs[job_id] for job_id in moves], now, settings)
    return {
        **plan, "state": "blocked" if blockers else "ready",
        "blockers": blockers, "retry_nodes": nodes,
    }


def plan_retry_placements(state, lease, jobs, now, settings):
    """Pack the whole retry set against the destination's current ledger."""

    inventory = lease_inventory(lease)
    assignments = list(active_assignments(state, lease["lease_id"]))
    quarantined = quarantined_nodes(state.get("gpu_health") or {})
    unavailable = {node.name: node.gpu_ids for node in inventory if node.name in quarantined}
    nodes = {}
    blockers = []
    # Fit larger requests first so a small retry does not split their capacity.
    for job in sorted(jobs, key=lambda j: (
        -j["request"]["nodes"], -j["request"]["gpus_per_node"],
        -j["request"]["cpus_per_node"], -j["request"]["memory_gb_per_node"], j["id"],
    )):
        request = ResourceRequest.from_dict(job["request"])
        reason = lease_placement_reason(
            lease, request, job_project(job), now, settings=settings,
            untimed_margin_seconds=(state.get("allocation") or {}).get("drain_before_end_seconds", 900),
        )
        if reason is None:
            choice = choose_first_fitting_job(
                inventory, assignments, [QueuedJob(job["id"], request)], unavailable,
                slurm_count_binding=True,
            )
            if choice is not None:
                assignments.append(choice[1])
                nodes[job["id"]] = [reservation.node for reservation in choice[1].reservations]
                continue
            reason = "insufficient_free_capacity"
        blockers.append({"job_id": job["id"], "reason": reason})
    return nodes, blockers
