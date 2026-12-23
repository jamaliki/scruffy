"""In-memory process and output plumbing for the controller."""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from .leases import LeaseSettings
from .models import NodeInventory
from .slurm import AllocationIncarnation, SlurmStep

MessageQueue = queue.SimpleQueue[dict[str, Any]]
MAX_OUTPUT_EVENT_BYTES = 65536


class OutputNotifier:
    """Coalesce log writes so noisy jobs cannot enqueue one object per chunk."""

    def __init__(self, messages: MessageQueue) -> None:
        self._messages = messages
        self._lock = threading.Lock()
        self._pending: dict[tuple[str, str], tuple[int, int]] = {}
        self._queued: set[tuple[str, str]] = set()

    def record(self, job_id: str, stream: str, offset: int, length: int) -> None:
        key = (job_id, stream)
        end = offset + length
        with self._lock:
            previous = self._pending.get(key)
            if previous is not None:
                offset, end = min(offset, previous[0]), max(end, previous[1])
            self._pending[key] = (offset, end)
            if key in self._queued:
                return
            self._queued.add(key)
            self._messages.put({"kind": "output_ready", "job_id": job_id, "stream": stream})

    def take(self, job_id: str, stream: str) -> tuple[int, int] | None:
        key = (job_id, stream)
        with self._lock:
            value = self._pending.get(key)
            if value is None:
                self._queued.discard(key)
                return None
            start, end = value
            chunk_end = min(end, start + MAX_OUTPUT_EVENT_BYTES)
            if chunk_end < end:
                self._pending[key] = (chunk_end, end)
                self._messages.put({"kind": "output_ready", "job_id": job_id, "stream": stream})
            else:
                self._pending.pop(key)
                self._queued.discard(key)
        return start, chunk_end - start

    def has_pending(self, job_id: str) -> bool:
        """Return whether a job still has log ranges awaiting journal events."""

        with self._lock:
            return any(key[0] == job_id for key in self._pending)


@dataclass(slots=True)
class RunningProcess:
    # Reattached Slurm steps have no handle to the old local ``srun`` client.
    process: subprocess.Popen[bytes] | None
    step_name: str | None
    readers: list[threading.Thread] = field(default_factory=list)
    closed_streams: set[str] = field(default_factory=set)
    output_offsets: dict[str, int] = field(default_factory=dict)
    cancel_deadline: float | None = None
    final_state: str | None = None
    final_reason: str | None = None
    client_signalled: bool = False
    step_cancelled: bool = False
    exit_seen_at: float | None = None
    absence_confirmations: int = 0
    last_absence_snapshot_at: float = 0.0
    last_accounting_snapshot_at: float = 0.0
    time_limit_deadline: float | None = None
    gpu_identity_checked_at: float | None = None


@dataclass(slots=True)
class LeaseSteps:
    """Fail-closed live-step snapshot for one lease allocation.

    ``ended`` is set only after the lease itself is confirmed gone. Its steps
    are then provably absent, so each refresh is a fresh empty snapshot.
    """

    slurm_job_id: str
    steps: tuple[SlurmStep, ...] = ()
    snapshot_at: float = 0.0
    last_query: float = 0.0
    query_error: str | None = None
    ended: bool = False


@dataclass(slots=True)
class Controller:
    root: Path
    inventory: tuple[NodeInventory, ...]
    launcher: str
    allocation_id: str
    slurm_job_id: str | None
    poll_interval: float
    cancel_grace: float
    drain_before_end_seconds: float
    state: dict[str, Any]
    journal: TextIO
    messages: MessageQueue
    output: OutputNotifier
    evacuate_before_end_seconds: float = 0.0
    allocation_incarnation: AllocationIncarnation | None = None
    running: dict[str, RunningProcess] = field(default_factory=dict)
    stopping: bool = False
    stop_announced: bool = False
    last_heartbeat: float = 0.0
    slurm_steps: tuple[SlurmStep, ...] = ()
    slurm_snapshot_at: float = 0.0
    last_slurm_query: float = 0.0
    slurm_query_error: str | None = None
    report_cursor: str | None = None
    workflow_signatures: dict[tuple[str, str], tuple[tuple[str, object], ...]] | None = None
    # Wall-clock times at which a workflow must be re-resolved even without a
    # state change, such as when an artifact producer's settling time ends.
    workflow_recheck_at: dict[tuple[str, str], float] = field(default_factory=dict)
    gpu_health_mode: str = "off"
    gpu_isolation: str = "gpu"
    legacy_report_projects: tuple[str, ...] = ()
    gpu_health_interval: float = 10.0
    health_worker_release_sha256: str = ""
    health_processes: dict[str, subprocess.Popen[bytes]] = field(default_factory=dict)
    health_step_name: str | None = None
    health_step_ids: dict[str, str] = field(default_factory=dict)
    health_launch_snapshot_at: dict[str, float] = field(default_factory=dict)
    health_retry_at: dict[str, float] = field(default_factory=dict)
    health_absence_confirmations: dict[str, int] = field(default_factory=dict)
    health_replaced_step_ids: dict[str, set[str]] = field(default_factory=dict)
    health_monitor_errors: dict[str, str] = field(default_factory=dict)
    health_ingest_errors: dict[str, str] = field(default_factory=dict)
    # Group commit: while commit_depth is positive, emit() appends events
    # without syncing the journal or replacing the snapshot. One commit then
    # publishes the batch and runs actions that must follow durability.
    commit_depth: int = 0
    commit_pending: bool = False
    after_commit: list[Callable[[], None]] = field(default_factory=list)
    # Satellite allocations. ``lease_settings`` is None without a pools file;
    # attached leases still work then.
    lease_settings: LeaseSettings | None = None
    # What ``serve`` was started with; ``lease.pools`` commands leave it alone.
    startup_lease_settings: LeaseSettings | None = None
    lease_steps: dict[str, LeaseSteps] = field(default_factory=dict)
    last_lease_observation: float = 0.0
    last_swap_check: float = float("-inf")
    lease_observation_error: str | None = None
    lease_absences: dict[str, int] = field(default_factory=dict)
    lease_idle_since: dict[str, float] = field(default_factory=dict)
    # Set when a job ends for a reason that admits an automatic retry, so the
    # controller admits the successor in the same tick.
    auto_recovery_pending: bool = False
    last_lease_heartbeat: float = 0.0
    last_lease_plan: float = 0.0
    user_gpus_in_use: int | None = None
    observed_lease_jobs: dict[str, str] = field(default_factory=dict)

    @property
    def hub(self) -> bool:
        """A Slurm controller with no primary allocation of its own."""

        return self.launcher == "slurm" and not self.slurm_job_id


def copy_stream(
    job_id: str,
    stream_name: str,
    source: BinaryIO,
    destination: Path,
    messages: MessageQueue,
    output: OutputNotifier,
) -> None:
    """Drain a launcher pipe into its canonical raw log."""

    try:
        with destination.open("ab") as target:
            while True:
                read_chunk = getattr(source, "read1", source.read)
                chunk = read_chunk(65536)
                if not chunk:
                    break
                offset = target.tell()
                target.write(chunk)
                target.flush()
                output.record(job_id, stream_name, offset, len(chunk))
    except Exception as exc:
        messages.put(
            {
                "kind": "output_error",
                "job_id": job_id,
                "stream": stream_name,
                "error": str(exc),
            }
        )
    finally:
        source.close()
        messages.put({"kind": "stream_closed", "job_id": job_id, "stream": stream_name})


def start_readers(
    running: RunningProcess,
    *,
    job_id: str,
    stdout_file: Path,
    stderr_file: Path,
    messages: MessageQueue,
    output: OutputNotifier,
) -> None:
    """Start both pipe drainers, closing any pipe whose thread cannot start."""

    if running.process is None:
        raise RuntimeError("local launcher process is missing")
    streams = (
        ("stdout", running.process.stdout, stdout_file),
        ("stderr", running.process.stderr, stderr_file),
    )
    for index, (stream_name, source, destination) in enumerate(streams):
        if source is None:
            raise RuntimeError(f"launcher {stream_name} pipe is missing")
        reader = threading.Thread(
            target=copy_stream,
            args=(job_id, stream_name, source, destination, messages, output),
            daemon=True,
        )
        try:
            reader.start()
        except Exception:
            for remaining_name, remaining_source, _ in streams[index:]:
                if remaining_source is not None:
                    remaining_source.close()
                running.closed_streams.add(remaining_name)
            raise
        running.readers.append(reader)


def signal_process(process: subprocess.Popen[bytes], sig: signal.Signals) -> None:
    """Signal a local launcher process group without a shell."""

    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return
    except OSError:
        try:
            process.send_signal(sig)
        except ProcessLookupError:
            pass


def stop_launcher(controller: Controller, running: RunningProcess) -> None:
    """Request launcher termination while retaining its resource assignment."""

    if running.client_signalled:
        return
    running.client_signalled = True
    if running.process is None or running.process.poll() is not None:
        return
    signal_process(running.process, signal.SIGTERM)
    if controller.launcher == "local":
        running.cancel_deadline = time.monotonic() + controller.cancel_grace


def abandon_processes(controller: Controller) -> None:
    """Best-effort cleanup after an unexpected controller exception.

    Persisted state keeps every assignment, so uncertainty remains fail-closed.
    """

    if controller.launcher == "slurm":
        # The replacement controller can recover these remote steps. Killing
        # them here would turn an ordinary controller crash into lost work.
        return

    for running in controller.running.values():
        stop_launcher(controller, running)
    deadline = time.monotonic() + controller.cancel_grace
    for running in controller.running.values():
        if running.process is None:
            continue
        try:
            running.process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            signal_process(running.process, signal.SIGKILL)
    for running in controller.running.values():
        if running.process is None:
            continue
        try:
            running.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
