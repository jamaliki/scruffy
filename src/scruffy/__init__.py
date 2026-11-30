"""Scruffy: a small queue for GPUs held inside a Slurm allocation."""

from importlib.metadata import PackageNotFoundError, version

from .client import (
    cancel_evacuation,
    cancel_job,
    cancel_jobs,
    drain_queue,
    explain,
    observe,
    preview_cancel_jobs,
    publish_event,
    resume_queue,
    status,
    submit_job,
    submit_workflow,
    summary,
    validate_workflow,
    wait_for_command,
    wait_for_event_ack,
    wait_for_job,
)
from .held_capacity import ensure_holds
from .models import ResourceRequest
from .storage import ConflictError

try:
    __version__ = version("scruffy-gpu")
except PackageNotFoundError:  # Running directly from a source checkout.
    __version__ = "0.1.1"

__all__ = [
    "ConflictError",
    "ResourceRequest",
    "__version__",
    "cancel_evacuation",
    "cancel_job",
    "cancel_jobs",
    "drain_queue",
    "ensure_holds",
    "explain",
    "observe",
    "preview_cancel_jobs",
    "publish_event",
    "resume_queue",
    "status",
    "submit_job",
    "submit_workflow",
    "summary",
    "validate_workflow",
    "wait_for_command",
    "wait_for_event_ack",
    "wait_for_job",
]
