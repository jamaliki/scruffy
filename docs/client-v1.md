# Scruffy client contract v1

This document defines the JSON-compatible interface used by CLI and Python
clients. The controller snapshot is authoritative for lifecycle and resource
ownership. Journal events are ordered notifications; the snapshot may already
include the effects of returned events.

A Slurm step can finish while its local `srun` client remains alive. The
controller checks active steps at most once per second per allocation. It
retains the reservation until two fresh snapshots show the known step absent
and terminal accounting matches the launch token and assigned nodes. It can
then stop the local launcher and use Slurm's exit code. A live step, failed
query, missing accounting or mismatched identity cannot release resources.
The controller keeps `--wait-for-children`; it never cancels the outer hold
to resolve a launcher that remains alive after its step ends.

The controller also publishes `cursor.json`, a small atomic sidecar containing
the queue identity and committed journal watermark. Observers use it for
polling so idle long-polls do not repeatedly decode the potentially large
`state.json`. The sidecar is replaced only after the journal is synced and the
matching snapshot has been atomically replaced. A missing or invalid sidecar
falls back to `state.json`, preserving compatibility with older queue roots.

## Operations

| Purpose | CLI | Python / MCP |
| --- | --- | --- |
| Submit | `scruffy submit -- ...` | `submit_job(...)` |
| Validate complete DAG | `scruffy validate-workflow FILE` | `validate_workflow(...)` |
| Submit complete DAG | `scruffy submit-workflow FILE` | `submit_workflow(...)` |
| Full state or one job | `scruffy status [JOB]` | `status(root, job_id=None)` |
| Job ID for a reference | `status`, `logs`, `wait`, `cancel` | `resolve_job_reference(root, reference, project_id=None)` |
| Bounded orientation | `scruffy summary` | `summary(root)`, MCP `overview()` |
| Resource availability | `scruffy resources` | MCP `resources()` |
| GPU identity and health | `scruffy gpus` | MCP `gpus()` |
| Inspect one GPU slot | `scruffy gpu NODE SLOT` | MCP `inspect_gpu(node, slot)` |
| Resource queue | `scruffy queue` | MCP `queue()` |
| Running jobs | `scruffy running` | MCP `running_jobs()` |
| Dependency-blocked jobs | `scruffy blocked` | MCP `blocked_jobs()` |
| Dependency explanation | `scruffy explain JOB_ID` | `explain(root, job_id)` |
| Snapshot and events | `scruffy observe` | `observe(root, ...)` |
| Wait for one terminal job | `scruffy wait JOB` | `wait_for_job(root, job_id)` |
| Bounded output tail | `scruffy logs JOB --tail N` | MCP `tail_job_output(...)` |
| Wait and inspect one job | - | MCP `wait_job(...)` |
| Publish workload state | `scruffy report KIND` | `publish_event(...)` |
| Request cancellation | `scruffy cancel JOB` | `cancel_job(root, job_id)` |
| Cancel many jobs | `scruffy cancel-jobs ...` | `cancel_jobs(root, ...)`, MCP `cancel_jobs` |
| Preview a bulk cancel | `scruffy cancel-jobs ... --dry-run` | `preview_cancel_jobs(root, ...)` |
| Wait for a command receipt | `scruffy cancel-jobs ... --wait` | `wait_for_command(root, request_id)` |
| Disable new launches | `scruffy drain` | `drain_queue(root)` |
| Resume after recovery | `scruffy resume` | `resume_queue(root)` |
| Evacuate selected jobs | `scruffy evacuate ...` | `request_evacuation(root, ...)` |
| Cancel an evacuation | `scruffy evacuate-cancel --request-id ID --cancel-request-id ID` | `cancel_evacuation(root, ...)` |
| Quarantine a GPU | `scruffy gpu-quarantine NODE UUID` | `quarantine_gpu(...)` |
| Clear GPU quarantine | `scruffy gpu-clear NODE UUID` | `clear_gpu_quarantine(...)` |
| Re-probe automatic GPU quarantine | `scruffy gpu-reprobe NODE UUID` | `reprobe_gpu(...)` |
| Leases, pools, and lease capacity | `scruffy leases` | `leases(root)`; MCP `resources()` |
| Check a pools file; changes nothing | `scruffy pools check FILE [--slurm]` | `client.check_pools(root, settings)` |
| Change or turn off pools without a restart | `scruffy pools set FILE`, `scruffy pools off` | `client.set_pools(root, settings)` |
| Attach another allocation | `scruffy lease attach SLURM_JOB_ID` | `attach_lease(root, ...)` |
| Ensure dedicated holds are attached | `scruffy lease ensure SLURM_JOB_ID ...` | `scruffy.ensure_holds(root, ids, ...)` |
| Release a lease | `scruffy lease release LEASE_ID` | `release_lease(root, ...)` |

All operations use `--root ROOT` or `SCRUFFY_ROOT`. Every participant must see
that directory at the same absolute path. CLI commands emit JSON except `logs`
and `observe --follow`, which are streaming interfaces.
The Python client supports Python 3.10 and newer. A remote producer may use a
different supported Python minor version from the controller because the
durable boundary is the versioned JSON-compatible filesystem contract.

Submission, full-state views, summaries, explanations, and observations accept
a project selector through `--project`, `SCRUFFY_PROJECT`, or the Python
`project_id` argument. Submission defaults to `default`; read operations remain
allocation-wide when no project is selected.

`JOB` in `status`, `logs`, `wait` and `cancel` is a job reference, resolved
client-side by `resolve_job_reference` before the operation runs: a job ID
(hot, pending or archived); then a request ID or a workflow task
`WORKFLOW_ID/TASK_ID` (a workflow ID may itself contain `/`), either of which
names the task's newest attempt; then a job name unique among hot and pending
jobs. The project selector scopes the last two steps; without one every
project with hot jobs is searched. Two different matches at one step raise an
error naming their job IDs. A reference that matches nothing is passed on
unchanged, so an unknown or just-submitted job ID behaves as before. The
controller, the request format and the MCP tools still take job IDs only.

## Job states

| State | Meaning | Holds resources | Terminal |
| --- | --- | :---: | :---: |
| `submitted` | Durable request not yet admitted by the controller | no | no |
| `queued` | Admitted and ready for placement | no | no |
| `blocked` | Waiting for a missing or unfinished dependency | no | no |
| `starting` | Placement reserved; launcher is starting | yes | no |
| `running` | Launcher step is confirmed active | yes | no |
| `finishing` | Process exited; output or Slurm reconciliation remains | yes | no |
| `cancelling` | Cancellation requested; release is not yet proven safe | yes | no |
| `succeeded` | Process exited successfully | no | yes |
| `failed` | Process or launch failed | no | yes |
| `cancelled` | Cancellation completed | no | yes |
| `lost` | Allocation, lease, or controller ended with unresolved work | no | yes |
| `rejected` | Request or workflow could not be admitted | no | yes |
| `skipped` | A `succeeded` dependency ended unsuccessfully, or an awaited artifact can no longer be published | no | yes |

Never infer a terminal result from output text or workload progress.

## State views

`status(root)` returns the full hot state, including durable `submitted`
requests not yet admitted by the controller. `status(root, job_id)` also looks
up compactly archived terminal jobs, and raises `KeyError` if the ID does not
exist. An archived result carries `"archived": true` and has the reduced field
set described under Retention. An archived job is read from its own small
record without decoding `state.json`; live jobs come from the snapshot, which
holds only live work and a small recent terminal window, so `summary`,
`queue`, `running`, `blocked`, and `resources` never read queue history.

Important hot-job fields are:

- `id`, `name`, `state`, and `submitted_at`.
- `project_id`, with legacy records normalized to `default`.
- `request`; live `assignment`; and historical `last_assignment` after release.
- Optional `lease_id` when the job runs on a lease rather than the primary
  allocation; the assignment carries the same `lease_id`.
- `started_at`, `finished_at`, `exit_code`, `signal`, `reason`, and `error`.
- Optional `workflow_id`, `task_id`, `attempt`, `needs`, `blockers`, and concrete
  `resolved_dependencies`.
- Optional immutable `provenance` paths and content digests.
- Optional bounded `workload` projection.
- Optional `stdout` and `stderr` paths relative to the queue root.

The hot job image may contain argv and environment overrides. Treat it as
sensitive. `summary(root, limit=20)` deliberately returns smaller job views,
grouped as `submitted`, `active`, `queued`, `blocked`, `requires_attention`, and
`recent_terminal`. It also returns exact state `counts`, including archived
terminal jobs, an `archived_jobs` total, node availability, and an
`as_of_cursor` suitable for starting incremental observation.
`allocation.heartbeat_age_seconds` is the age of the controller's last
heartbeat (refreshed every few seconds); a large value means no controller is
serving the queue root, for example after its hold allocation was replaced.
The MCP `overview()` carries the same field, project scope, counts, aggregate
capacity and lease totals, and the cursor. By default it gives only the GPU
monitor status and current evacuation status, without job rows, per-device
samples, evacuation targets, or evacuation history. An MCP cursor reset also
returns this compact overview. Pass `overview(verbose=True)` for the full
summary, including the diagnostic fields. The CLI and Python `summary` output
are unchanged.

The focused CLI and MCP views return that same cursor with compact job
identities. `queue` contains `submitted` and `queued`; `running` contains every
resource-holding active state; `blocked` contains only dependency-blocked jobs.
`resources` reports aggregate and per-node free and total GPU, CPU, and memory
capacity without assignment details. Its node rows also expose
`unavailable_gpu_ids` and bounded `gpu_devices` identity/status records. `gpus`
returns every device with `scheduler_state`; `inspect_gpu` adds the node CUDA
probe and monitor policy. Stable physical identity is `(node, uuid)`. `slot` is
Scruffy's current admission ID and can be remapped after hardware maintenance.
Paginate job views while `more` is true, then inspect only the selected item
that needs detail.

GPU scheduler states are `free`, `assigned`, `stopped`, `parked`, `node_held`,
`health_unknown`, and `quarantined_observed`. `stopped` identifies the
quarantined UUID; for a sentinel-held quarantine it is the slot the hold's
sentinel occupies, and `parked` is a sentinel still searching. `gpus` also
returns `holds`, and `overview(verbose=True)`/`summary` return `gpu_holds`: per held
quarantine its `node`, `uuid`, `state` (`searching`, `holding`, `waiting`, or
`failed`), holding sentinel `job_id`, `blocked_by` job IDs, tracked
`sentinels`, and `detail`. Job views carry `system` (`"gpu_hold"` for a
sentinel, otherwise null); cancelling a system job returns `job.cancel_ignored`
with reason `system_job`. `node_held` means the node is withheld because health evidence
or the configured placement contract cannot safely isolate one physical GPU.
With the default `gpu` isolation, healthy peers remain `free` and their Slurm
workers use count-based allocation. A job placed on a node with a mappable
quarantined GPU uses an explicit physical-GPU mask and verifies the physical
mapping before exec; `node` isolation is the conservative fallback.

Operational job views use scheduler-relevant order: running jobs are newest
started first, blocked jobs are newest admitted first, and queued jobs are
highest priority first. Queue order is the request's explicit `priority`
(higher first), then the dynamic fair share: projects holding fewer GPUs come
first, with controller-owned FIFO order breaking ties. The scheduler
recomputes that order after every placement and backfills past requests that do
not currently fit.

`priority` is an optional top-level integer of a job spec or workflow task, from
-1000 to 1000 (CLI `submit --priority`, Python `submit_job(priority=...)`, MCP
`submit_job` `priority`). It defaults to 0 and is omitted from the spec when 0,
so existing request identities are unchanged; a non-zero value is part of the
request identity. Higher values are placed first, before project usage and
FIFO order; negative values defer work behind default-priority jobs. Backfill
still places a lower-priority job that fits when a higher one does not. An
automatic retry inherits its predecessor's priority. Job views report
`priority`. A controller older than this field ignores it.

`inherit_slot` is an optional top-level boolean of a job spec or workflow task
with non-empty `needs` (CLI `submit --inherit-slot`, Python
`submit_job(inherit_slot=True)`, MCP `submit_job` `inherit_slot`). It is
omitted when false, so it is part of request identity only when set, and it
is rejected without `needs`. When the task becomes ready because its last
needed task finished, its job records `handoff`:
`{job_id, lease_id, nodes, until}` naming that task, the allocation, the nodes
it freed, and a deadline 60 seconds after it finished. Until then the
scheduler first tries to place the task on exactly those nodes, before
priority and fair share; if it does not fit, ordinary order applies. Job views
report `inherit_slot` and `handoff`; an automatic retry keeps the flag. A
controller older than this field ignores it on single submissions and rejects
it in workflow tasks.

`explain(root, job_id)` returns the job, its resolved upstream job IDs and
states, current blockers, and a short explanation. MCP `inspect_job` is the
bounded projection of this view. `tail_job_output` reads only stdout or stderr
owned by that job and is capped at 64 KiB. Compact archived job and workflow
metadata remains sufficient for older terminal-job lookup and dependency
explanation.

## Submission

A successful submission returns:

```json
{
  "job_id": "job-...",
  "project_id": "koochak",
  "state": "submitted",
  "deduplicated": false
}
```

With `deduplicated: false`, the response means a new immutable request is
durable. With `deduplicated: true`, an identical pending request or persistent
identity receipt was found; `state: "submitted"` is an acknowledgement, not the
job's current lifecycle state. Query `status` when that distinction matters.
Submission never waits for admission, dependencies, earlier jobs, or startup.

`request_id` is an idempotency key scoped to the project. Reusing it with an
identical specification returns the same job ID with `deduplicated: true`.
Reusing it with a different specification raises `ConflictError`. Omitting it
creates a new job on every call. Its exact identity digest is retained in the
compact archive even after detailed job state expires.

A transient I/O failure while the controller reads an immutable request defers
admission to a later poll without deleting the request or consuming its ID.
Decodable but invalid requests, including a `job_id` that disagrees with its
directory, are rejected and permanently consume that ID.

## Evacuation

`scruffy evacuate` is a durable, idempotent operator request:

```text
scruffy --root ROOT evacuate [--job ID | --project ID [--workflow ID]] \
  [--after-task TASK --after-artifact ARTIFACT] [--request-id ID] [--wait] \
  [--timeout SECONDS] [--resume-after] [--retry-on-hold SLURM_JOB_ID]
```

The scope selects running jobs only. The controller first disables new
launches, records the exact target identity, and journals the signal decision
before sending `USR1`. A target is signalable only when its current launch
token, assignment, and allocation incarnation still match the request. Local
jobs use the owned process group; Slurm jobs use the exact numeric worker step,
never the outer allocation or a stale PID. Each target is signalled at most
once, with an immutable receipt closing the signal/crash window.

An in-progress operation can be cancelled with:

```text
scruffy --root ROOT evacuate-cancel --request-id ORIGINAL_ID \
  --cancel-request-id STABLE_ID [--resume]
```

Cancellation is durable and idempotent by `STABLE_ID`. It transitions the
operation to `cancelled` without signalling, changing, or fabricating anything
for its target jobs. Drain state is preserved by default; `--resume` clears an
existing evacuation drain explicitly. Cancelling a completed or partial
operation replays its immutable terminal history rather than changing it.

The operation state is `requested`, `signalling`, `waiting`, `complete`,
`partial`, or `cancelled`. Target outcomes are `completed`, `checkpointed`,
`retry_queued`,
`not_restartable`, `timed_out`, and `lost`. A policy-enabled job that publishes
a strict checkpoint after the request and exits 75 becomes `failed` with
`reason=evacuated`; the controller admits at most one deterministic successor
when `recovery.retry_on` includes `evacuated` and the attempt budget remains.
Timeout never kills a target automatically. `--wait` is bounded by the target
grace deadline and succeeds only for `complete`; `--resume-after` clears the
drain only after every target completes or queues a retry. Partial operations
remain drained and return nonzero.

To move a single job from the primary allocation to a running attached hold,
use `scruffy evacuate --job ID --retry-on-hold SLURM_JOB_ID --resume-after --wait`.
Before draining or signalling, the controller checks that the job can retry and
that its existing resource request, project scope, and time limit fit the hold.
The retry can launch only on that lease, even if another allocation has room.
If the hold stops accepting work before placement, the retry stays queued;
cancel it and submit a new attempt if you need to change its destination.
This pin applies to the evacuation retry only, not to later recovery attempts.
`--wait` reports rejection or retry admission; use `scruffy status` to verify
the retry actually launched. The allocation's scheduled drain still applies.
Both the client and controller must support this option; an older controller
rejects the command without signalling. Python callers pass `retry_on_hold`.

An evacuation may be armed before its workflow exists with the paired
`--after-task TASK --after-artifact ARTIFACT` options. They require project and
workflow scope and identify one exact strict artifact publication from the
capability-authenticated producer. Arming does not drain or pause launches;
the publication activates the ordinary evacuation before its report receipt
is acknowledged. `--wait --timeout SECONDS` bounds waiting for an armed or
active request without cancelling it. Python callers use `after_task` and
`after_artifact` on `request_evacuation`; publishers may use
`publish_event(..., wait=True, timeout=SECONDS)` to await the immutable receipt.

For a live campaign pinned to a pre-capability report client, an operator may
start `serve --legacy-report-project PROJECT` (repeatable). Only those projects
retain the earlier queue-root-write trust for reports with no launch token.
Incorrect supplied tokens remain rejected; other projects remain strict. The
allowlist is attested in allocation metadata and must be supplied on restart.
Unsigned publications still cannot activate capability-authenticated armed
evacuations. Upgrade the campaign client before removing this exception.

The CLI prints a generated request ID before submitting a request when one was
not supplied. Reusing an ID with the same scope and options is a replay; using
it with different options is rejected. The current operation and durable
terminal history are present in `status`, `summary`, `explain`, dashboard, and
MCP projections.

`--evacuate-before-end-seconds` on `scruffy serve` starts this same state
machine at the configured allocation deadline offset. Its default is `0`; the
legacy drain-before-end setting remains separate and is not an evacuation.

CLI and MCP submissions require an explicit GPU count. Zero means CPU-only and
defaults to one CPU and 4 GB; a positive count defaults to 14 CPUs and 128 GB
per GPU. Python callers provide an explicit `ResourceRequest`. The optional
`time_limit_seconds` is an authoritative controller deadline, not workload
metadata.

The optional `allowed_nodes` and `exclude_nodes` lists in `resources` (CLI
`--allowed-nodes`, `--exclude-nodes`; MCP `submit_job` parameters of the same
names) constrain placement: every selected node must be allowed and none
excluded. Lists are non-empty, unique by case-insensitive short hostname, and
serialized sorted; an unset list is omitted, so unconstrained requests keep
their identity digests. Admission rejects a request naming a node outside the
primary allocation and live leases with reason `unknown_nodes` (a hub accepts
any name; with lease pools an excluded name may be a future lease node), and a
request whose allowed nodes cannot fit with `request_cannot_fit`. An allow-list
never drives a new elastic lease. A controller older than this field rejects
such a request as invalid rather than ignoring the constraint.

`validate_workflow` and `submit_workflow` accept one complete DAG of at most 256
tasks. Every task has explicit argv, absolute cwd, resources, and dependency
objects. Validation rejects missing tasks, duplicate identities, cycles, and
requests which cannot fit the current inventory when one is available.
Submission publishes one immutable envelope; the controller revalidates it and
admits every task or none. Accepted tasks are recoverable from one
`submission.admitted` journal record.

On a queue with live leases or a published lease-pool view, the client
leaves capacity checks to the controller rather than using only primary
inventory. `submit-workflow FILE --hold ID` validates the DAG structure,
ensures the listed holds are attached, and submits the same envelope. The
optional `holds` field in the CLI response lists the resulting attachment
states and is not part of workflow identity. For Python launchers, call
`scruffy.ensure_holds(root, ids)` before your existing submission. The helper
uses the current lease command protocol and does not request new capacity.

Workflow identity is `(project_id, workflow_id, task_id)`; dependencies only
resolve inside that project. Task IDs cannot contain `:`. A succeeded task
identity remains unique for the workflow and project. A terminal non-success attempt (`failed`, `cancelled`, `lost`,
`rejected`, or `skipped`) may be replaced by a new job using the same
`workflow_id` and `task_id` with a new `request_id`. Resolution and explanation
use the newest valid attempt.

A skipped job's `reason` is `dependency_unsatisfied` when a `succeeded`
dependency ended unsuccessfully, or `condition_unsatisfied` when the newest
attempt of an artifact producer ended without the awaited typed publication
and that result is final: no automatic retry is due, its report inbox is
empty, and 10 minutes have passed since it finished (immediately when the
producer itself never ran). Until then the blocker keeps reason
`condition_pending` with the producer's terminal state. Scruffy does not retry
skipped dependants automatically; submit their next attempts explicitly.

Workflow tasks may opt into the strict recovery object below; its
`max_attempts` includes the first attempt and is capped at 10:

```json
{
  "max_attempts": 4,
  "retry_on": ["allocation_replaced", "allocation_incarnation_changed", "lease_ended", "evacuated"],
  "evacuation": {"signal": "USR1", "grace_seconds": 600}
}
```

The object has no extension fields. `signal` is restricted to `USR1`.
Recovery from a verified evacuation is described above. Outside an evacuation,
Scruffy automatically creates one replay-safe successor only for `allocation_replaced`,
`allocation_incarnation_changed`, and `lease_ended` (the attempt's lease
allocation ended under it), preserving argv, cwd, environment, resource,
dependency, artifact, and recovery declarations. Only the attempt's own
terminal reason counts and becomes the successor's `retry_reason`: an attempt
that ended for any other reason, such as `application_exit`, is never retried
automatically, including at a later allocation replacement. Successors expose
`predecessor_job_id`, `successor_job_id`, `retry_reason`, and `retry_exhausted`
in inspection, summaries, and archives. Non-restartable tasks and exhausted
policies remain terminal `lost` jobs.

## Observation and cursors

One-shot `observe` returns:

```json
{
  "snapshot": {"jobs": {}, "nodes": {}},
  "events": [],
  "next_cursor": "queue-...:3:42:12345",
  "latest_cursor": "queue-...:3:47:13789",
  "more": false,
  "reset": false
}
```

Cursors are opaque and private to one reader:

1. Start from `summary.as_of_cursor`, or call `observe` without `after` to begin
   at the current committed journal tail.
2. Process returned events in sequence order, then persist `next_cursor`.
3. While `more` is true, request the next page immediately with that cursor.
4. Otherwise, long-poll with `wait_seconds` or CLI `--wait`.
5. If `reset` is true, the cursor belongs to another queue or to an expired
   journal generation. Rebuild from the returned full hot snapshot and save the
   new cursor. `reset_reason` distinguishes queue replacement, journal rotation,
   and a bounded hub buffer miss.

Calling `observe` without a cursor returns current state but does not replay old
journal events. `latest_cursor` indicates the committed journal tail at response time.
`next_cursor == latest_cursor` with `more: false` means the reader is caught up.
The active and immediately previous journal generations are retained, but
observation never replays across a generation boundary; a stale cursor resets.

`include_output=True` or CLI `--output` expands each `job.output` reference by
adding `data.text`. `observe --follow` maintains its cursor internally and emits
an initial snapshot followed by events as JSON Lines. It emits another snapshot
after a cursor reset. Use one-shot observation when the caller must persist
resumable state.

A project-filtered observer receives job events only for that project, while
allocation-wide events remain visible. Its cursor still advances over every
suppressed global-journal record, so unrelated project traffic is not replayed.
Node capacity and free resources remain allocation-wide.

## Journal events

Controller events contain these common fields:

- `v`, `queue_id`, `seq`, `event_id`, `kind`, and `allocation_id`.
- `recorded_at`, the controller recording time.
- Optional `job_id`, its authoritative `project_id`, complete `job` image, and
  event-specific `data`.

Lifecycle kinds use `allocation.*` and `job.*`. A `job.output` event has this
`data` object:

```json
{
  "job_id": "job-...",
  "stream": "stdout",
  "log": "jobs/job-.../stdout.log",
  "offset": 0,
  "length": 128
}
```

Workload events additionally preserve producer `occurred_at`, `source`, and
`source_event_id`; their contract is [events-v1.md](events-v1.md). Consumers
must ignore unknown fields and event kinds so compatible additions do not break
v1 readers. A contained per-item storage failure is published as a `notice`
whose `data.kind` is `storage.item_skipped`; the controller continues serving
unrelated work.

`lease.*` events (`requested`, `submitted`, `pending`, `running`, `updated`,
`attached`, `releasing`, `ended`) carry the complete lease image in
`data.lease`; `lease.pool_backoff` carries `data.pool` and `data.pool_status`.
Lease commands report through `lease.attached`, `lease.attach_ignored`,
`lease.releasing`, `lease.release_ignored`, or `command.rejected`, matched by
`data.request_id`; their receipts carry an `outcome` with `state` and
`lease_id`. A `lease.pools` command reports through `lease.pools_changed`, whose
`data.lease_pool_command` holds the `current` settings (null when off) and the
`startup` settings they replace. Its receipt's `outcome` has the state
`pools_changed` and the list `enabled_pools`.

`resource.gpu_health_changed` contains `data.transitions` plus the complete
bounded `data.gpu_health` projection needed for replay. Scruffy journals health
status changes and operator actions, not every periodic metric sample.

## Retention

Hot state contains every nonterminal job, terminal jobs that a later
controller step still needs (targets of an in-progress evacuation and `lost`
tasks awaiting their automatic retry), and the newest 100 other terminal jobs.
The controller archives older terminal jobs as soon as more than 125 are hot,
at most 512 per tick, so a large backlog drains over a few ticks. Archived
jobs move to records marked `archived: true`.
These retain identity, lifecycle results and timestamps, workflow metadata,
recovery lineage and policy, resource request, final placement, and immutable
provenance references. They drop cwd, argv, environment, live assignment,
blockers, workload projection, and output paths. The state exposes per-state `archived_counts`;
`summary.counts` combines these with hot counts, while detailed summary lists
and unqualified `status(root)` remain hot views.

Archiving is journaled as one `jobs.archived` record per project (its
`project_id`, job IDs, and count deltas), so project-filtered observers see
only their own project's records.
It neither rotates the journal nor resets observer cursors; MCP waits do not
wake for it by default. Per-job stdout and stderr outlive hot state: the
`retained_log_jobs` list keeps the log directories of the 1,000 most recently
archived jobs that started, and older directories are removed after the
record that releases them is committed. Dependency resolution, explanations,
and `status(root, job_id)` read archived records by job ID or workflow.

Journal history and workload-report idempotency receipts retain the active and
immediately previous generations. Request idempotency is different: its compact
receipt persists after the full job image is evicted.

Compact request receipts and workflow archive entries persist for the lifetime
of the queue root. They therefore grow as O(total jobs) small files and inodes,
even though retained terminal-job detail and journal history are bounded.

## Commands and process exit

`cancel_job`, `drain_queue`, and `resume_queue` durably spool a command and
return immediately:

```json
{"job_id": "job-...", "request_id": "...", "state": "cancel_requested"}
```

```json
{"request_id": "...", "state": "drain_requested"}
```

```json
{"request_id": "...", "state": "resume_requested"}
```

The corresponding outcome event repeats `request_id`. The controller applies
pending commands in batches and publishes each batch with one snapshot commit,
so an outcome becomes visible within one controller tick of being applied; the
command file is removed only after that commit. Cancellation retains its
assignment until launcher exit, output closure, and Slurm reconciliation prove
release safe. Cancelling any terminal job, including an archived one, produces
`job.cancel_ignored` rather than `command.rejected`.

`cancel_jobs` spools one bulk command for many jobs:

```json
{"request_id": "ops-cleanup-1", "state": "cancel_requested",
 "selector": {"states": ["blocked"], "project_id": "koochak"}}
```

The selector names `job_ids` (at most 10,000 IDs of at most 128 characters;
the encoded selector is at most 1 MiB), filters, or both (their
intersection). Filters are `states` (a non-empty subset of `queued`,
`blocked`, `starting`, `running`, and `finishing`; required unless `job_ids`
is given), `project_id`, `workflow_id`, `workflow_id_prefix`,
`request_id_prefix`, `name_prefix`, and `submitted_before` (ISO 8601 with a
UTC offset). The controller resolves the selector once against its hot state.
A named job still awaiting admission defers the whole command to a later
tick. It then cancels at most 512 jobs per tick, each with its ordinary
`job.cancelled` or `job.cancelling` event carrying `data.bulk_request_id`, and
each job records `cancel_request_id`. `jobs.cancel_started` (which journals
the resolved operation), `jobs.cancel_progress` after each tick that advances
it (not a wake-up for MCP waits by default), and the outcome
`jobs.cancel_completed` repeat `request_id` and carry `counts`:
`matched = cancelled + cancelling + ignored`, where `ignored` jobs were already
terminal or cancelling, plus `unknown` named IDs. The same summary is kept as
`outcome` in the command's immutable receipt, which `wait_for_command` returns.
Events carry the selector with an explicit ID list replaced by
`job_id_count`; the receipt keeps the full command (a command too large for a
4 MiB receipt is kept by its SHA256, which retries still match).
An invalid selector produces `command.rejected` and a rejected outcome.
Progress of an unfinished operation appears in `summary.bulk_operations`.
Reusing a `request_id` with the same selector is an idempotent retry. On MCP,
`cancel_jobs` exists only on project-pinned servers and always adds that
project to the selector; `dry_run=true` previews and `wait_seconds` waits up
to 300 seconds for the outcome.

`quarantine_gpu`, `clear_gpu_quarantine`, and `reprobe_gpu` use the same
immutable command inbox. Their correlated outcome is
`resource.gpu_health_changed`; an unknown
`(node, uuid)` produces `command.rejected`. Automatic quarantine requires three
consecutive CUDA, thermal-slowdown, or uncorrectable-ECC failures and never
clears itself after later good samples. A failed NVIDIA query produces no valid
sample; in `serve --gpu-health enforce`, missing or stale telemetry withholds
the node from new GPU work.
The default `observe` mode records and displays automatic health state without
withholding capacity. An explicit operator quarantine stops only that GPU
when `--gpu-isolation=gpu` (the default), or the whole node with
`--gpu-isolation=node`, until `gpu-clear`, regardless of monitor mode. In
Slurm mode with `gpu` isolation it is enforced by a sentinel job holding the
device (see the README), so the GPU need not be known to a health monitor;
its UUID must have the `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` form. Exact
multi-node GPU binding uses one common slot set on every node; if that cannot
be represented, Scruffy does not guess. Start with `--gpu-isolation=node` when
whole-node withholding is the required fallback.
`gpu-reprobe` uses the controller's latest clean, non-stale monitor sample to
release an automatic quarantine and emits the same correlated health event. It
rejects stale or failing evidence and never overrides an operator-owned
quarantine; use `gpu-clear` for that explicit override.

Queue drain disables new launches on all holds. Running jobs continue,
queued jobs remain durable, and controller restarts preserve the drain. A
replacement allocation or an explicit `scruffy resume` clears it.

A same-allocation controller restart reattaches existing Slurm steps but starts
with new launches paused. Queued jobs and dependency transitions remain durable
without consuming resources. `scruffy resume` asynchronously clears this
recovery pause or an explicit drain after the operator has checked the
snapshot. Its outcome is `allocation.launches_resumed` or
`allocation.resume_ignored`, correlated by `request_id`.

`scruffy serve --start-paused` provides the same inspection barrier when a new
Slurm allocation adopts an existing queue root. Active jobs from the old
allocation become `lost`; queued and blocked jobs are retained even when they do
not fit the replacement inventory. `allocation.handover` summarizes the
transition. New submissions continue to be validated against the live
inventory. When Slurm publishes a primary allocation deadline, `serve` drains
the primary 900 seconds before it by default and keeps the leases open.
Configure the interval with
`--drain-before-end-seconds` or disable it with `0`.

Use `lease drain HOLD --wait` and `lease resume HOLD --wait` to change
placement on one hold. `HOLD` can be a lease ID, a Slurm job ID, or
`primary`. These commands leave running jobs and any queue-wide drain
unchanged. Their receipts report `drained`, `resumed`, or `rejected`.
`evacuate --hold HOLD` drains only that hold and selects running jobs on
it. With `--retry-on-hold SLURM_JOB_ID`, its checkpoint retries can launch
only on that attached hold. For a scoped evacuation, use `lease resume`
to reopen placement after the operation ends.

`lease swap SOURCE REPLACEMENT --dry-run` reads the queue snapshot and
returns the predicted jobs to move or leave on the source, and any
replacement placement blockers. It does not query Slurm or create a
command. A live swap takes the Slurm job ID of a dedicated replacement
hold. It waits for a pending replacement without draining the source.
Once the replacement can fit the retries, Scruffy stops new placement on
the source and reserves the replacement for those retries until they
start. Other holds keep launching jobs. The checkpoint protocol applies
only to jobs configured to retry after evacuation. Jobs already
finishing, jobs without that policy, and jobs whose time limit fits
before the source deadline can finish on the source.

Use a stable `--request-id` to retry the same swap request. `--wait` waits
for the retries to start on the replacement, the remaining source work to
finish, and an attached source to detach. A primary source stays drained.
Scruffy does not cancel attached Slurm holds. A client timeout leaves the
swap running; use `evacuate-cancel REQUEST_ID` to stop the operation. This
does not undo checkpoints or retries that have already happened. Reopen
the source separately with `lease resume` if it is still active. The two
holds must overlap long enough for a checkpoint and retry.
Scruffy accepts one evacuation or swap at a time per queue.

For waiting jobs, `explain` reports each hold's remaining time, free GPUs,
CPUs and memory, and the reason the job cannot currently fit there, if
any. This is a snapshot of placement, independent of dependency readiness
or a queue-wide pause. A timed job needs its time limit plus 120 seconds
on the primary or an attached hold. Untimed jobs need an attached hold
outside its ending margin or a primary outside its drain window.
Elastic leases use the pool's time limits and margin.
`pool_options` lists each configured pool with `fits` and the `reason` it would
never request a lease for this job.

CLI exit conventions are:

- `0` for a successful client operation and for `wait` on a succeeded job.
- `1` for `wait` on a non-success terminal state without a process exit code.
- `1..125` for `wait` on a failed process, derived from its exit code.
- `2` for invalid input, unknown jobs, conflicts, storage errors, or wait timeout.
- `130` when Ctrl-C reaches a client command such as `observe --follow`.
  `serve` handles SIGINT/SIGTERM as a graceful shutdown and returns `0`. In
  Slurm mode it leaves worker steps running for the next controller to reattach;
  replacing the outer allocation still makes unresolved active jobs `lost`.

Python callers should expect `ValueError` for invalid input, `KeyError` for an
unknown job, `ConflictError` for idempotency-key reuse, and `TimeoutError` from a
timed-out `wait_for_job`.

## Trust and durability

Clients only create immutable requests, commands, and workload reports. The
controller alone assigns resources and appends globally sequenced events. Queue
contents, argv, environment overrides, output, and annotations are plaintext.
Protect filesystem access and pass secret-file paths rather than secret values.

The shared filesystem must provide atomic rename and cluster-coherent `flock`
across all nodes. Lustre `localflock` is not sufficient, and Scruffy cannot
detect a filesystem that silently treats these locks as node-local.

For each accepted job, Scruffy writes immutable mode-0444 request, launch, and
result records under `provenance/JOB_ID/`. The launch record is injected as
`SCRUFFY_PROVENANCE_PATH`; it contains exact argv, scheduler reservation,
resource request, and concrete dependency attempts. `SCRUFFY_ASSIGNMENT_SHA256`
identifies that reservation. In Slurm mode, `SCRUFFY_GPU_IDS` is the
authoritative step-selected GPU visibility, and `SCRUFFY_GPU_UUIDS`, when the
worker's identity probe succeeded, lists the physical UUIDs of those devices in
CUDA ordinal order. Job views carry the same identity as `gpu_devices`, a list
of `{node, uuid, name, index, cuda_index, pci_bus_id}` (`index` is the
`/dev/nvidiaN` minor; the UUID is the authoritative identity), and
`gpu_identity_error` when a probe failed or found the wrong number of devices;
compact running views carry `gpus`, a list of `{node, index, uuid}`. Archived
jobs keep both fields. A job started by an older worker has neither.
Provenance stores an environment digest, not raw environment values.

The controller numbers immutable task attempts but does not invent retries,
dynamically fan out workflow tasks, or store artifact bytes. Clients submit
those jobs explicitly and keep artifact bytes elsewhere.
