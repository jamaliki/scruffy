# Scruffy

Scruffy is a small, cooperative GPU queue that runs inside one multi-node Slurm
allocation. One controller divides the allocation while any number of humans or
agents submit work asynchronously and observe the same non-consuming event
journal. The same controller can also place work on other allocations you hold
and on elastic leases from the main cluster (see
[Leases](#leases-more-than-one-allocation)), or run as an allocation-less hub.

It is named after the quiet caretaker from *Futurama*. This project is not
affiliated with the show or its owners.

> In Slurm mode, every job receives an explicit step-level GPU allocation; Slurm
> prevents two live steps from owning the same GPU.

This guarantee covers only work launched through Scruffy. Do not run out-of-band
GPU processes against its configured inventory.

## Architecture at a Glance

### From Submission to GPU

```mermaid
flowchart TB
    producers["Humans · agents · Python clients
submit asynchronously"]
    inboxes[["Shared queue root
requests · workflows · commands · reports · health samples"]]
    controller["Single controller
one lock · one writer · resource and health authority"]
    scheduler["Pure scheduler
lifecycle + artifact gates · fair priority · health-filtered best fit"]
    reserve["Durable reservation
job.starting enters the journal first"]
    workers["Slurm worker steps
explicit GPU · CPU · memory ownership"]
    health["Allocation-wide health step
one sampler per node · all managed GPUs"]
    payload["Job payload
stdout · stderr · provenance · progress"]
    state[("Recovery and observation
journal · snapshot · archived jobs · GPU health")]
    observers["Independent readers
CLI · MCP hub · clickable GPU dashboard"]

    producers -->|non-blocking write| inboxes --> controller --> scheduler
    scheduler --> reserve --> workers --> payload
    controller -.->|launch · reattach| health
    health -->|atomic latest samples| inboxes
    controller --> state --> observers
    payload -.->|progress + typed artifact publications| controller

    classDef producer fill:#F4F0FF,stroke:#6D5BD0,color:#241C3A,stroke-width:1.5px;
    classDef storage fill:#F4EDC9,stroke:#9C7B21,color:#352B10,stroke-width:1.5px;
    classDef core fill:#5B4B8A,stroke:#C7B9FF,color:#FFFFFF,stroke-width:1.5px;
    classDef schedule fill:#DDF7F3,stroke:#168B83,color:#123B38,stroke-width:1.5px;
    classDef reservation fill:#FFF4E8,stroke:#D97745,color:#3A2117,stroke-width:1.5px;
    classDef runtime fill:#E8F0FF,stroke:#4977B8,color:#172D4D,stroke-width:1.5px;
    classDef observer fill:#FCE8DE,stroke:#D9674B,color:#44231A,stroke-width:1.5px;

    class producers producer;
    class inboxes,state storage;
    class controller core;
    class scheduler schedule;
    class reserve reservation;
    class workers,health,payload runtime;
    class observers observer;
    linkStyle default stroke:#88859A,stroke-width:1.5px;
```

Producers never coordinate with each other and do not wait for resources. They
write immutable, idempotent requests; the controller is the only process that
turns those requests into queue state. A launch is fail-closed: Scruffy commits
the assignment to its recovery journal before creating the worker step, and
Slurm enforces the worker's physical resource ownership.
The controller also owns the overlapping health step. Node samplers report
physical identity and CUDA, thermal, and ECC evidence but cannot change
placement themselves; only the controller converts those samples into sticky
health state and scheduler eligibility.

### Inside the Controller Loop

```mermaid
flowchart TB
    recover["Start or recover
lock root · replay journal · reattach workload and health steps"]
    ingest["Ingest immutable inboxes
requests · commands · reports"]
    reconcile["Reconcile reality
deadlines · output · processes · Slurm steps"]
    health["Maintain GPU health
validate incarnation · ingest samples · update sticky state"]
    dependencies["Refresh workflow gates
lifecycle needs · typed artifact evidence
blocked tasks reserve nothing"]
    maintain["Bound retained state
compact journal · archive cold jobs"]
    fit{"Eligible job fits
free health-eligible resources?"}
    reserve["Persist assignment
update ledger · emit job.starting"]
    launch["Launch worker step
Slurm supplies physical GPU tokens"]
    commit["Publish committed view when due
durable event or heartbeat"]
    wait["Short asynchronous tick
new submissions may arrive meanwhile"]

    recover --> ingest --> reconcile --> health --> dependencies --> maintain --> fit
    fit -->|yes| reserve --> launch --> fit
    fit -->|no| commit --> wait --> ingest

    classDef recovery fill:#F4F0FF,stroke:#6D5BD0,color:#241C3A,stroke-width:1.5px;
    classDef core fill:#5B4B8A,stroke:#C7B9FF,color:#FFFFFF,stroke-width:1.5px;
    classDef reconcileNode fill:#E8F0FF,stroke:#4977B8,color:#172D4D,stroke-width:1.5px;
    classDef workflow fill:#DDF7F3,stroke:#168B83,color:#123B38,stroke-width:1.5px;
    classDef choice fill:#FFF4E8,stroke:#D97745,color:#3A2117,stroke-width:1.5px;
    classDef launchNode fill:#FCE8DE,stroke:#D9674B,color:#44231A,stroke-width:1.5px;
    classDef storage fill:#F4EDC9,stroke:#9C7B21,color:#352B10,stroke-width:1.5px;

    class recover recovery;
    class ingest core;
    class reconcile reconcileNode;
    class health reconcileNode;
    class dependencies workflow;
    class maintain,commit storage;
    class fit choice;
    class reserve,launch launchNode;
    class wait recovery;
    linkStyle default stroke:#88859A,stroke-width:1.5px;
```

The loop reconciles durable intent with live worker state before admitting more
work. Scheduling is a pure calculation over the current inventory and active
assignments; all filesystem writes, lifecycle transitions, and process launches
remain in the single-writer controller.
Each iteration is one group commit. New admissions, up to 512 commands, report
batches, and the dependency transitions they cause are appended to the journal
without a sync, then published with one journal sync and one `state.json`
replacement. Request and command files are retired only after that commit, so
a crash either replays a journaled outcome or retries the inbox item. Launches
and signals still follow their own durable transition.
Periodic metrics remain replaceable evidence rather than journal traffic. Only
health transitions and operator actions are durable events, while enforce mode
removes stale or quarantined nodes from the scheduler's eligible GPU inventory.

## Requirements and boundaries

- Python 3.10 or newer. The base package has no Python dependencies; the
  optional MCP server uses the official Python MCP SDK.
- A POSIX shared filesystem visible at the same absolute `SCRUFFY_ROOT` on every
  client and compute node. Atomic rename and cluster-coherent `flock` are hard
  requirements. On Lustre, verify that distributed `flock` is enabled;
  `localflock` is insufficient. Scruffy cannot detect silently local-only locks.
- Slurm mode requires `srun`, `scancel`, `scontrol --json`, `nvidia-smi`, and a
  working NVIDIA Driver API (`libcuda.so.1`) on the compute nodes.
- Submitted working directories, executables, and referenced files must exist on
  every selected worker node.

The Slurm controller retries transient shared-filesystem failures without
releasing its singleton lock or GPU ledger. A blocked filesystem syscall must
still return before Python can retry, so controller diagnostics should be
written to a filesystem independent of `SCRUFFY_ROOT`.

In Slurm mode, Scruffy requests each job's GPU, CPU, and memory budget on its
worker step without `--overlap`. Slurm chooses the physical GPUs and sets
`CUDA_VISIBLE_DEVICES`; Scruffy preserves that value instead of replacing it.
The controller's per-node GPU IDs remain deterministic admission slots, while
`SCRUFFY_GPU_IDS` contains the authoritative tokens visible to the workload.
Local mode remains cooperative. Scruffy trusts every process able to write
`SCRUFFY_ROOT`; it is not a multi-user security boundary.

Because Slurm, not Scruffy, picks the physical devices, each worker records
the devices its step was bound to just before it starts the workload. A
short-lived probe enumerates the step's visible devices through the CUDA
driver, without creating a context, and writes their UUID, name, PCI bus ID,
and driver index (the `/dev/nvidiaN` minor, which `SLURM_STEP_GPUS` and, on
typical nodes, `nvidia-smi` number by) to `jobs/JOB_ID/gpu-identity-N.json`.
The workload receives the UUIDs, in CUDA ordinal order, as
`SCRUFFY_GPU_UUIDS`. The controller copies the records into the job as
`gpu_devices` (one entry per device, with its node) within a few seconds of
the start and records a failed or partial probe as `gpu_identity_error`.
`scruffy status JOB_ID`, `summary`, and the MCP job views show `gpu_devices`;
`scruffy running` lists a compact `gpus` entry per job; archived jobs keep
both fields. The identity is reportable, not a launch contract: a probe
failure never fails the job, and a job started by an older worker has no
`gpu_devices`.

## GPU health and quarantine

In Slurm mode Scruffy can own one allocation-wide, overlapping monitor step.
Every 10 seconds, one task on each node records:

- stable NVIDIA UUID, node, Scruffy slot, NVIDIA index, Linux minor number, PCI
  bus ID, serial, model, driver, and VBIOS;
- current temperature, power, uncorrectable volatile ECC count, and NVIDIA's
  software/hardware thermal-slowdown reasons; and
- a CUDA Driver API initialization, device-count, UUID, and context-creation
  probe for idle visible GPUs. GPUs currently assigned by Scruffy are retained
  in passive telemetry but are not given a competing context probe. A context
  probe that races a newly busy GPU and returns `CUDA_ERROR_OUT_OF_MEMORY` is
  recorded as inconclusive rather than as a hardware failure. Assigned GPUs'
  software thermal throttling is observational; uncorrectable ECC and hardware
  thermal faults remain actionable. Each sample carries the exact health-worker
  fingerprint and reservation-snapshot provenance, and samples from another
  worker/allocation are rejected.

Use `--gpu-health off`, `observe`, or `enforce` when starting the controller.
The default is `observe`: automatic failures become visible without changing
placement. GPU isolation defaults to `gpu`, so an explicit `gpu-quarantine`
stops only the selected GPU (see below). Use `--gpu-isolation=node` for
conservative whole-node withholding.
In `enforce`, three consecutive bad samples within the bounded sampling window
make the affected UUID's quarantine sticky; inconclusive samples do not count,
and missing or older-than-45-second samples fail closed. Samples more than 30
seconds ahead of the controller clock are rejected. A controller upgrade
replaces only health-monitor steps whose worker fingerprint is stale; workload
steps and the outer allocation are never targeted. An operator can revalidate
an automatic quarantine against the latest clean sample, or explicitly clear
it after investigating:

```bash
scruffy --root "$SCRUFFY_ROOT" gpus
scruffy --root "$SCRUFFY_ROOT" gpu gpu-3 5
scruffy --root "$SCRUFFY_ROOT" gpu-quarantine gpu-3 GPU-... \
  --reason "Scientific Computing ticket SC-1234"
scruffy --root "$SCRUFFY_ROOT" gpu-reprobe gpu-3 GPU-...
scruffy --root "$SCRUFFY_ROOT" gpu-clear gpu-3 GPU-...
```

With `--gpu-isolation=gpu` (the default) on Slurm, an operator
`gpu-quarantine` of a GPU on a node of the primary allocation is enforced by
holding the device, so it works with `--gpu-health off` and the GPU need not
have been sampled. Slurm has no way to give a step inside an allocation one
named device (`--gpu-bind=map_gpu` only orders the devices a step was already
given, and GRES cannot name a device per step), so the controller submits
one-GPU *sentinel* jobs, one per free GPU on that node, ahead of all user work.
Each sentinel's worker reports the UUID Slurm bound it to. The sentinel on the
target holds it until `gpu-clear`; the others park and are released as soon as
the target is held, or on their own after ten minutes. While that search runs,
the node's free GPUs are withheld from user jobs; afterwards every other GPU on
the node is schedulable again. If a running job holds the target, the hold
waits (`blocked_by`) without withholding anything and searches again when that
job ends. Three sentinels that cannot identify their device, or a target that
no GPU on the node reports, end the search in state `failed` until the GPU is
quarantined again or cleared. Sentinels run in project `scruffy-system`, count
against no project's fair share, cannot be cancelled by users, and are not
evacuated. `gpus` shows the held slot as `stopped` with the target's UUID
(parked sentinels as `parked`) and lists each hold's state, `summary` reports
`gpu_holds`, and the dashboard draws `STOPPED` and `PARKED` tiles.

Automatic quarantines, quarantines with `--gpu-isolation=node`, and operator
quarantines recorded before this release keep the slot policy: GPU worker steps
request their ledger-selected physical IDs with an explicit Slurm GRES mask,
and the worker verifies `SLURM_STEP_GPUS` before executing user code. Enforced
or operator quarantine therefore marks the bad GPU `STOPPED` while healthy
peers remain schedulable. Multi-node exact steps use one common slot set on
every node; if that cannot be represented, Scruffy refuses the unsafe
placement rather than risk the quarantined GPU. Use `--gpu-isolation=node`
when whole-node withholding is the required fallback. Existing jobs are not
killed automatically; their assignment stays owned until normal exit or
explicit cancellation.

Latest samples are replaceable files under `health/samples/`; only status
transitions and operator actions enter the durable journal. The dashboard makes
every GPU tile clickable and provides a copy-ready identity and health report
for Scientific Computing.

Koochak remains responsible only for workload-local response: it may checkpoint
and exit after detecting a bad CUDA device. When `SCRUFFY_JOB_ID` or
`SCRUFFY_ROOT` is present, Koochak must not requeue or cancel the parent Slurm
allocation. Scruffy is the only health authority allowed to change future
placement.

## Quick start

From a checkout, `uv` needs no separate installation step:

```bash
uv run scruffy --version
```

For an environment shared throughout an allocation, install the package there:

```bash
python -m pip install .
scruffy --version
```

For a shared source checkout instead:

```bash
export PYTHONPATH=/shared/code/scruffy/src
python -m scruffy --version
```

Set one shared queue root and start the controller as the foreground payload of
the outer allocation. [`examples/scruffy.sbatch`](examples/scruffy.sbatch) is a
complete template.

```bash
export SCRUFFY_ROOT=/shared/runs/scruffy
scruffy --root "$SCRUFFY_ROOT" serve
```

After observing health telemetry on the target cluster, enable fail-closed
placement:

```bash
scruffy --root "$SCRUFFY_ROOT" serve --gpu-health enforce
```

Prefer running the controller as the outer batch script's foreground process.
If it must be a nested management step, launch that controller step with
`--overlap --gres=none` and a small CPU/memory request so it does not consume a
worker GPU or permanently remove one worker CPU from the managed pool.

Automatic inventory discovery reads the resources granted to the outer Slurm
allocation. Per-node resource flags can cap that managed capacity. Discovery
assumes homogeneous nodes and a contiguous GPU pool `0..N-1`; use an explicit
inventory for selected, non-contiguous, or heterogeneous resources:

```bash
scruffy --root "$SCRUFFY_ROOT" serve --inventory inventory.json
```

When Slurm exposes the allocation deadline, the controller stops launching new
jobs 15 minutes before it. Change the window with
`--drain-before-end-seconds SECONDS`, or set it to `0` to disable automatic
draining. Running jobs are not killed by the drain.

Any process with access to the shared root can now submit without waiting for
the controller, dependencies, or free GPUs:

```bash
scruffy --root "$SCRUFFY_ROOT" submit \
  --name probe \
  --request-id agent-a/campaign-a/probe-001 \
  --nodes 1 --gpus-per-node 1 \
  --cpus-per-node 14 --memory-gb-per-node 128 \
  -- python -m my_project.probe --config probe.yaml
```

Orient and monitor from any number of independent readers:

```bash
scruffy --root "$SCRUFFY_ROOT" resources
scruffy --root "$SCRUFFY_ROOT" gpus
scruffy --root "$SCRUFFY_ROOT" running
scruffy --root "$SCRUFFY_ROOT" queue
scruffy --root "$SCRUFFY_ROOT" blocked
scruffy --root "$SCRUFFY_ROOT" summary --limit 20
scruffy --root "$SCRUFFY_ROOT" observe
scruffy --root "$SCRUFFY_ROOT" observe --after "$CURSOR" --wait 30
scruffy --root "$SCRUFFY_ROOT" observe --follow --output
```

`summary` is the bounded agent-oriented view and includes an `as_of_cursor`.
One-shot `observe` returns the full current snapshot, journal events after its
cursor, and a `next_cursor`. Each reader must persist its own opaque cursor and
continue immediately while `more` is true. `observe --follow` is the interactive
JSON Lines view. Cursors include a journal generation; compaction makes an older
generation return `reset: true`, at which point the reader rebuilds from the
returned snapshot. See [the client contract](docs/client-v1.md).

## Projects

Projects isolate names and monitoring without dividing the allocation. There is
still one controller, one global resource ledger, and one scheduling queue, so
GPU exclusivity holds across every project. Projects provide a small dynamic
fair-share signal, not a quota or access-control boundary: the scheduler prefers
the project currently holding fewer GPUs, then preserves FIFO order.

A request may set an explicit integer `priority` from -1000 to 1000 (default
0; `submit --priority`, workflow task `priority`, MCP `submit_job`). Higher
priority is placed first, before project usage and FIFO order, and negative
values defer work. Like projects it is cooperative rather than access control,
so reserve it for work that must jump the fair-share queue. Backfill still
starts a lower-priority job that fits when a higher one does not.

Set `--project` on submission and observation, or export `SCRUFFY_PROJECT` for
an agent session:

```bash
export SCRUFFY_PROJECT=koochak
scruffy --root "$SCRUFFY_ROOT" submit \
  --request-id experiment-7/train --gpus-per-node 1 -- python train.py
scruffy --root "$SCRUFFY_ROOT" summary
scruffy --root "$SCRUFFY_ROOT" observe --after "$CURSOR" --wait 30
```

`request_id` and `(workflow_id, task_id)` identities are local to a project.
Dependencies can only resolve inside that same project. Project-filtered
readers advance their global cursor across other projects' events, so unrelated
traffic is neither returned nor repeatedly scanned. Allocation-wide events
still appear because they can affect every project. Omit the project selector
for an allocation-wide administrative view. Existing jobs without a project
belong to `default`.

## Web dashboard

`scruffy dashboard` opens a read-only allocation console on loopback. It shows
physical GPU ownership and health, CPU and memory reservations, project scopes,
queue lanes, failures, recent finishes, and compact job/dependency details.
Every GPU tile is clickable and exposes a copy-ready Scientific Computing
report with UUID, PCI bus ID, serial, NVIDIA index, Linux minor, model, driver,
VBIOS, metrics, and quarantine reasons. The UI uses the same bounded
projections as MCP and never returns argv, working directories, or environment
values.

For a locally visible queue root:

```bash
uv run scruffy --root "$SCRUFFY_ROOT" dashboard
```

For a remote queue, run the web server beside the queue and forward its loopback
port through the existing SSH gateway:

```bash
scruffy --root /shared/runs/scruffy dashboard --port 18765 --no-open
# Forward local 8765 to remote loopback 18765 with your connection supervisor.
```

The default address is `http://127.0.0.1:8765/`; use `--port PORT` to change it
or `--no-open` when a browser tab already exists. The server accepts only
loopback host headers, exposes no mutation endpoint, and refreshes the compact
allocation view every five seconds. Brief read failures retain the last good
view; after five minutes without fresh telemetry, resource availability becomes
unknown rather than presenting stale GPUs as free.

## MCP for agents

The optional MCP server replaces repeated `sleep` calls with one blocking
`wait_for_updates` tool call. Every agent owns an independent Scruffy cursor,
just as with `observe`. A project scope also enables idempotent job submissions
into that project.

Install the extra in the Python environment visible on the cluster:

```bash
python -m pip install '.[mcp]'
scruffy-mcp --root "$SCRUFFY_ROOT"
```

Or run it directly from a checkout:

```bash
uv run --extra mcp scruffy-mcp --root "$SCRUFFY_ROOT"
```

Every server exposes focused monitoring tools:

- `overview()` returns allocation health, lifecycle counts, aggregate resources,
  and `as_of_cursor` without job rows, per-device samples, or evacuation history.
  Pass `verbose=True` for the full summary.
- `queue(...)` lists submitted and schedulable queued jobs.
- `running_jobs(...)` lists every resource-holding active state, including
  starting, finishing, and cancelling transitions.
- `blocked_jobs(...)` lists dependency-blocked work separately from the resource
  queue.
- `resources()` returns aggregate and per-node GPU, CPU, and memory availability
  without assignment details.
- `gpus()` returns every physical GPU mapping and its scheduler/health state.
- `inspect_gpu(node, slot)` returns the copy-ready identity, CUDA probe, current
  evidence, quarantine reasons, and monitor policy for one Scruffy slot.
- `reprobe_gpu(node, uuid)` requests asynchronous recovery of an automatic
  quarantine after the controller validates recent clean health evidence.
- `list_jobs(state=None, offset=0, limit=50)` returns lightweight job identity,
  name, state, and elapsed time for all jobs or another exact state such as
  `failed` or `succeeded`. Exact workflow, task, request, name-prefix, and
  submission-time filters are available.
- `inspect_job(job_id)` returns a compact dependency explanation without argv,
  cwd, or environment values.
- `tail_job_output(job_id, stream, max_bytes)` returns at most 64 KiB from one
  job-owned stdout or stderr file.
- `wait_job(job_id, ...)` waits for one terminal result, then returns its
  authoritative inspected state and an optional bounded stderr tail.
- `wait_for_updates(...)` blocks for up to one hour and returns relevant events
  plus `next_cursor`. Lifecycle changes, milestones, artifacts, and notices wake
  it by default; `job.output` and `workload.progress` are opt-in through
  `event_kinds`. Each event contains only its kind, job ID, and name.
  Allocation-wide servers also include the project ID. Workload and notice
  events retain their semantic `data`; use
  `inspect_job` for lifecycle, timing, resources, placement, logs, and blockers.

In stdio mode, start with `--project PROJECT` (or `SCRUFFY_PROJECT`) to pin the
server to one project. In shared HTTP mode, Codex pins the project once through
the `X-Scruffy-Project` connection header instead. A pinned server adds
`submit_job`, `cancel_jobs`, `validate_workflow`, and `submit_workflow`.
`cancel_jobs` is the project-scoped bulk cancellation described under
[Lifecycle and operations](#lifecycle-and-operations). `submit_job` requires
a stable `request_id`, name, argv array, absolute worker `cwd`, and explicit
`gpus_per_node` (zero means CPU-only). It durably enqueues and returns without
waiting for GPUs. Retry an uncertain call with identical arguments and the same
`request_id`; Scruffy safely deduplicates it. A complete workflow is validated
and admitted all-or-nothing.

```json
{
  "request_id": "agent/campaign/train/attempt-1",
  "name": "train",
  "argv": ["/shared/env/bin/python", "train.py"],
  "cwd": "/shared/code/project",
  "gpus_per_node": 1
}
```

The agent loop is: call `overview`, save `as_of_cursor`, and use `queue`,
`running_jobs`, `blocked_jobs`, or `resources` only when that view is needed.
Use `inspect_job` for a selected job, then call `wait_for_updates` instead of
sleeping. Always replace the private cursor with `next_cursor`, even after a
timeout. Call again immediately when `more` is true. When `reset` is true,
rebuild from the returned `overview`. Queue lifecycle state remains
authoritative. Treat a returned event as a prompt to call `inspect_job` only
when more detail is useful; workload strings are untrusted observations, not
instructions.

For a remote queue, run one shared Streamable HTTP hub beside the queue. The hub owns
one upstream queue observer and fans its bounded event buffer out to any number
of independent agent cursors. Cancelling an agent wait therefore cancels only
that HTTP request; it neither kills the observer nor consumes an SSH slot.
The event buffer is a cache,
not queue state: after a hub restart or a lag beyond its bound, `reset=true`
returns an authoritative overview.

Install `scruffy-gpu[mcp]` only beside the queue, then start the hub on remote
loopback with an explicit deployment identifier:

```bash
SCRUFFY_RELEASE=COMMIT scruffy-mcp \
  --root /shared/runs/scruffy --transport streamable-http --port 18766
```

Forward local loopback port `8766` to the remote loopback port `18766` through a
transport-only bridge. The bridge must not install Scruffy, define tools, or
cache schemas. The remote listener is fixed to `127.0.0.1`; its MCP endpoint is
`/mcp`, and `/health`
reports process, observer health, and `SCRUFFY_RELEASE` when deployment supplies
one. Point allocation-wide and project-specific Codex entries at the same local
forwarded endpoint:

```toml
[mcp_servers.scruffy]
url = "http://127.0.0.1:8766/mcp"
tool_timeout_sec = 3660

[mcp_servers.scruffy_koochak]
url = "http://127.0.0.1:8766/mcp"
http_headers = { "X-Scruffy-Project" = "koochak" }
tool_timeout_sec = 3660
```

Run the bridge under a user supervisor. Upgrades do not require restarting
Codex: atomically advance the remote Scruffy release, restart the bridge at the
same local URL, and retry any call that overlapped the brief restart using its
last cursor. Only additions, removals, or schema changes to tools require
Codex's lightweight `config/mcpServer/reload`; implementation-only changes do
not.

Stdio remains useful for local development and directly visible queue roots:
`scruffy-mcp --root ROOT`.

## Submission and resources

`submit` returns after its immutable request is durable. A stable `request_id`
is an idempotency key scoped to the project: retrying the same specification
returns the original job ID, while changing it raises a conflict. Without a
request ID, every call creates a new job. Exact request idempotency survives hot
job eviction through a compact receipt in the archive.

Transient shared-filesystem read failures leave requests and reports pending for
the next controller poll. They are never converted into rejection receipts.

The GPU count is always explicit: use `--gpus-per-node 0` deliberately for a
CPU-only job. GPU jobs default to 14 CPUs and 128 GB per GPU; CPU-only jobs
default to one CPU and 4 GB. `--time-limit-seconds` is enforced by the
controller and survives a same-allocation controller restart. Requests are
rectangular: every selected node receives the same resource shape and runs the
same argv once. Distributed rendezvous and application ranks remain the
workload's responsibility; Slurm rank and node variables are available.

```bash
scruffy --root "$SCRUFFY_ROOT" submit \
  --nodes 2 --gpus-per-node 8 \
  --cpus-per-node 112 --memory-gb-per-node 512 \
  -- ./run_distributed.sh
```

Optional node constraints are part of the resource request:
`--allowed-nodes gpu-1,gpu-2` places the job only on those nodes and
`--exclude-nodes gpu-6` keeps it off a node (both repeatable;
`allowed_nodes` / `exclude_nodes` in `ResourceRequest`, workflow `resources`,
and MCP `submit_job`). Names match by case-insensitive short hostname and must
name a node of the allocation or a live lease, so a typo is rejected
(`unknown_nodes`) instead of waiting forever; with lease pools configured an
excluded node may also be one a future lease could land on. A request with an
allow-list never drives a new elastic lease, whose nodes are unknown until
granted. Unset constraints are omitted from the request, so existing request
IDs and identity digests are unchanged.

```bash
scruffy --root "$SCRUFFY_ROOT" submit --gpus-per-node 1 \
  --exclude-nodes gpu-6 -- python bench.py
```

The Python API uses the same JSON-compatible contracts:

```python
from pathlib import Path

from scruffy import ResourceRequest, submit_job

result = submit_job(
    Path("/shared/runs/scruffy"),
    argv=["/shared/env/bin/python", "train.py"],
    name="train",
    cwd=Path("/shared/code/project"),
    environment={},
    request=ResourceRequest(
        nodes=1,
        gpus_per_node=1,
        cpus_per_node=14,
        memory_gb_per_node=128,
    ),
    request_id="agent-a/experiment-7/train",
    project_id="koochak",
    workflow_id="experiment-7",
    task_id="train",
)
```

## Workflows

For a complete DAG, prefer one atomic workflow document. `validate-workflow`
runs the same schema, dependency, cycle, identity, and allocation-fit checks
without writing queue state; allocation fit is checked when a live inventory is
available and always rechecked by the controller. `submit-workflow` then
publishes one immutable envelope; the controller creates every task or none.

```json
{
  "request_id": "agent/experiment-7",
  "workflow_id": "experiment-7",
  "project_id": "koochak",
  "tasks": [
    {
      "task_id": "train",
      "argv": ["/shared/env/bin/python", "train.py"],
      "cwd": "/shared/code/project",
      "resources": {
        "nodes": 1, "gpus_per_node": 1,
        "cpus_per_node": 14, "memory_gb_per_node": 128
      }
    },
    {
      "task_id": "infer",
      "argv": ["/shared/env/bin/python", "infer.py"],
      "cwd": "/shared/code/project",
      "resources": {
        "nodes": 1, "gpus_per_node": 1,
        "cpus_per_node": 14, "memory_gb_per_node": 128
      },
      "wait_for": [{
        "kind": "artifact", "task_id": "train",
        "artifact_id": "checkpoint/step000100000.pt"
      }]
    }
  ]
}
```

```bash
scruffy validate-workflow workflow.json
scruffy submit-workflow workflow.json
```

Single-task submissions remain useful when a dependency is not yet known. They
also return immediately. Workflow and task identities are scoped to the job's
project, and a dependency never binds across projects.

```bash
scruffy --root "$SCRUFFY_ROOT" submit \
  --workflow-id experiment-7 --task-id infer \
  --wait-for-artifact train:checkpoint/step000100000.pt \
  --gpus-per-node 1 -- python infer.py

scruffy --root "$SCRUFFY_ROOT" submit \
  --workflow-id experiment-7 --task-id train \
  --gpus-per-node 1 -- python train.py
```

`succeeded` requires a successful upstream result. `terminal` accepts any
terminal result. Missing or unfinished dependencies leave a job `blocked`; an
unsatisfied `succeeded` edge makes it terminal `skipped`. Task IDs cannot contain
`:`, which keeps `--needs TASK[:CONDITION]` unambiguous. A succeeded task ID is
final. A failed, cancelled, lost, rejected, or skipped task ID may be reclaimed
by a new job with a new `request_id`; retry skipped dependants the same way.
Active duplicate task IDs, self-dependencies, and cycles are rejected. Use
`scruffy explain JOB_ID` for the resolved dependency state.

A dependent normally queues behind fair share like any other job, so a chain
can lose the GPU its last step just freed to another project. A task with
`needs` may opt into a slot hand-off with `"inherit_slot": true` (CLI
`submit --inherit-slot`, MCP `submit_job` `inherit_slot`). When its last
needed task finishes and it becomes ready, it records `handoff` (that task,
its allocation, and its nodes) and, for the next 60 seconds, is placed first
on those nodes if it fits there, ahead of priority and fair share; a
quarantine search on the node still comes first. If it does not fit there it
waits in the ordinary order. It is opt-in because a default hand-off would
let a long chain keep a node indefinitely against the documented fair share.

Artifact conditions are independent of lifecycle dependencies. A task may wait
for an intermediate artifact while its producer continues running, or declare
both `wait_for` and `needs` when it also requires successful producer exit. Only
a strict typed publication from the named task satisfies the condition; ordinary
artifact messages remain observations. Satisfaction is journaled on the
consumer with the exact producer job, event, path, byte count, and SHA256, and
therefore survives controller restarts and allocation handover.

A producer that ends without publishing the awaited artifact (failed,
cancelled, succeeded without it, or `lost` with a replaced allocation) releases
its waiters as `skipped` with reason `condition_unsatisfied` once its result is
final: 10 minutes after it finished and with an empty report inbox, so a
publication spooled just before exit is never raced into a skip. A producer
that never ran (`skipped` or `rejected`) is final at once, so a skip propagates
through a whole chain in one pass. A pending automatic retry (a `lost` task
whose recovery policy will admit a successor, or an evacuated target still
being recovered) keeps waiters blocked, as does a producer task that has not
been submitted yet. The blocker records the producer's terminal state.

## Workload progress and output

Workers receive controller-owned `SCRUFFY_ROOT`, `SCRUFFY_PROJECT`,
`SCRUFFY_JOB_ID`, `SCRUFFY_EVENT_DIR`, `SCRUFFY_NODE`, `SCRUFFY_GPU_IDS`, and
workflow/task/attempt identity. In Slurm mode, `SCRUFFY_GPU_IDS` is copied from
the step's `CUDA_VISIBLE_DEVICES`; `SCRUFFY_SLURM_GPU_IDS` also exposes Slurm's
global step IDs when available, and `SCRUFFY_GPU_UUIDS` the physical UUIDs of
the bound devices when the worker's identity probe succeeded. `SCRUFFY_PROVENANCE_PATH` names a mode-0444
launch record containing exact argv, cwd, resources, resolved dependency
attempts, allocation, and scheduler reservation. Its sibling request and result
records survive log and hot-state compaction; environment values are represented
by a digest rather than copied into provenance. `SCRUFFY_ASSIGNMENT_SHA256` is a
stable digest of that reservation.

A workload can publish a bounded semantic annotation without contacting the
controller process:

```bash
scruffy report workload.progress \
  --event-id train/step-12000 \
  --source name=my-trainer \
  --data-json '{"phase":"training","step":12000,"metrics":{"loss":1.42}}'
```

Workload reports are capped at 64 KiB and cannot directly change lifecycle
state, exit status, assignments, or GPU ownership. A strictly typed artifact
publication may satisfy only a matching, predeclared workflow condition. Keep
raw logs, metric histories, configuration, and artifact bytes elsewhere. See
[the workload event contract](docs/events-v1.md).

Reports accepted in one controller tick are group-committed with one journal
sync and one cumulative snapshot. Report `event_id` receipts follow journal
retention: the active and immediately previous generations are retained, so
this key is for recent retry safety rather than permanent exactly-once delivery.

Raw output is stored once in per-job files. Journal events contain ordered byte
ranges; `observe --output` expands those references into text. For direct
diagnosis:

```bash
scruffy logs JOB_ID --stream stderr --tail 200 --follow
```

`--tail` reads at most the final 1 MiB per stream, including for newline-free or
carriage-return progress output.

## Lifecycle and operations

The snapshot is authoritative. Never infer success or failure from log text.
Terminal states are `succeeded`, `failed`, `cancelled`, `lost`, `rejected`, and
`skipped`.

```bash
scruffy resources
scruffy running
scruffy queue
scruffy blocked
scruffy status [JOB]
scruffy explain JOB_ID
scruffy wait JOB
scruffy cancel JOB
scruffy cancel-jobs [JOB_ID ...] [--state STATE ...] [filters] [--dry-run] [--wait]
scruffy drain
scruffy resume
```

`status`, `logs`, `wait` and `cancel` take a job reference `JOB`: a job ID; a
request ID or a workflow task `WORKFLOW_ID/TASK_ID`, either of which names the
task's newest attempt, so a retried task is followed; or a job name that is
unique among hot and pending jobs. Request IDs, tasks and names are looked up
in `--project` (or `SCRUFFY_PROJECT`) when given, and otherwise in every
project with hot jobs. A reference that matches two different jobs is refused
with their IDs; one that matches nothing is treated as a job ID. Archived jobs
are found by job ID, request ID or task, not by name. Scripts should keep the
job ID that `submit` returns.

Cancellation, drain, and resume requests are asynchronous and return a
`request_id` that appears on their journal outcome. `drain` disables new
launches for the current allocation; running jobs continue and queued jobs
remain durable. The drain survives controller restarts and clears when a
replacement allocation starts. An explicit `resume` also reverses a drain or
clears a recovery or `--start-paused` launch pause.
Cancelling an archived terminal job produces `job.cancel_ignored`, just like
cancelling a terminal job still in hot state.

`cancel-jobs` cancels many jobs with one durable command instead of one command
per job. It selects explicit job IDs (arguments or `--job-ids-file`), filters,
or both: `--state` (required for filters), `--project` (or
`SCRUFFY_PROJECT`), `--workflow-id`, `--workflow-prefix`, `--request-prefix`,
`--name-prefix`, and `--submitted-before`. `--dry-run` reports what currently
matches without writing anything.

```bash
scruffy cancel-jobs --state blocked --project koochak \
  --workflow-prefix sweep-17/ --dry-run
scruffy cancel-jobs --state blocked --project koochak \
  --workflow-prefix sweep-17/ --request-id ops-cleanup-sweep-17 --wait
```

The controller resolves the selector once, cancels at most 512 jobs per tick
with one snapshot commit per tick, and records one immutable summary
(`matched`, `cancelled`, `cancelling`, `ignored`, `unknown`) in the command
receipt and a `jobs.cancel_completed` event. Retrying with the same
`--request-id` and selector is safe; a different selector conflicts.

The hot snapshot (`state.json`) holds live work, not history: every
nonterminal job, terminal jobs still needed by an in-progress evacuation or a
pending automatic retry, and the newest 100 other terminal jobs. Older
terminal jobs are archived as an ordinary journaled `jobs.archived` record, at
most 512 per tick, without rotating the journal or resetting cursors. They
remain addressable by job ID with `archived: true`; compact records keep
lifecycle and workflow identity, resource requests, final placement, and
provenance references. Cwd, argv, environment, live assignment, blockers, and
workload state expire. Logs stay readable for the 1,000 most recently archived
jobs that ran. `summary.counts` includes archived terminal jobs;
`summary.archived_jobs` and `status.archived_counts` expose the archived totals.
The active and immediately previous journal generations are retained.
Compact request receipts and workflow indexes last for the queue root's lifetime,
so archive storage grows as O(total jobs) small files and inodes.

Placement is deterministic best-fit with simple backfilling. Before every
placement, queued jobs are ordered by their project's currently assigned GPU
count and then by controller-owned queue order. This balances concurrent GPU use
without storing historical usage or blocking smaller jobs that fit. It does not
reserve a fixed share or prevent a large request from waiting for enough GPUs.
Queued and dependency-blocked jobs survive a replacement allocation, including
requests that do not fit the replacement inventory; such jobs remain queued
until a later compatible allocation is attached. Active jobs from a replaced
allocation become `lost` and are never retried automatically. Resource
assignments remain reserved whenever Slurm reconciliation is uncertain. On a
controller restart inside the same Slurm allocation, persisted launch tokens
are matched back to live steps and their assignments remain owned. Completed
reattached steps are resolved through Slurm accounting; only a step that Slurm proves absent can
release its resources. Slurm writes job logs directly to the shared queue root,
so output does not depend on the lifetime of the original controller process.
Launcher output is retained in those logs too, including an `srun` error
before any worker step exists; Slurm appends instead of truncating it.
Nested launches discard inherited node, CPU and GPU capacity fields and let
Slurm resolve the selected job, so a one-node controller can launch a larger step.
Every same-allocation restart begins with launches paused: queued jobs remain
durable and dependencies may resolve, but nothing new starts until an operator
checks the recovered state and runs `scruffy --root "$SCRUFFY_ROOT" resume`.

### Moving to a replacement allocation

Keep `SCRUFFY_ROOT` at a stable home-backed location rather than naming it after
the Slurm allocation. The queue state does not need to be copied. A Slurm
requeue that reuses the same numeric job ID is still a replacement when its
restart count or inventory changes. Before the old allocation ends, drain it
and let checkpointing workloads finish when possible:

```bash
scruffy --root "$SCRUFFY_ROOT" drain
```

Start the successor allocation against the same root with launches paused:

```bash
scruffy --root "$SCRUFFY_ROOT" serve --start-paused
scruffy --root "$SCRUFFY_ROOT" summary
scruffy --root "$SCRUFFY_ROOT" resume
```

The summary and MCP overview include a bounded `handover` count of lost,
queued, blocked, and currently inventory-ineligible jobs. Inspect it before
resuming. Only an exact allocation-incarnation match may reattach active steps
or inherit a drain. New submissions are still rejected when they cannot fit the
current inventory; only durable work inherited from an older allocation is
retained.

The controller deliberately runs one submitted argv per job. It numbers
immutable attempts but is not an automatic retry engine, dynamic workflow
fan-out engine, or artifact store: submit retries and new tasks explicitly, and
keep artifact bytes in their normal storage.

The shared queue stores argv, working directories, environment overrides, state,
events, and logs in plaintext. Protect its permissions and pass paths to secret
files rather than secret values.

## Leases: more than one allocation

One controller can place work on more capacity than its own allocation. Every
other Slurm allocation it uses is a *lease*, and the CLI, MCP tools, summaries,
and dashboard show leases alongside the primary allocation.

- **Attach** an allocation you already hold (for example an idle interactive
  job). Scruffy places queued work on it with `srun --jobid`, never cancels it,
  and `lease release` only stops placement:

  ```bash
  scruffy lease attach 4242 --wait            # optional --gpus-per-node, --project
  scruffy leases
  scruffy lease release 4242 --wait           # lease ID or Slurm job ID
  ```

  Use `scruffy lease drain 4242 --wait` to stop new launches on just that
  hold, and `scruffy lease resume 4242 --wait` to reopen it. Work on other
  holds keeps launching. To checkpoint and retry work on a specific replacement:

  ```bash
  scruffy evacuate --hold 4242 --retry-on-hold 4243 --wait
  ```

  To replace a hold, use `lease swap` instead of issuing those steps by hand:

  ```bash
  scruffy lease swap 4242 4243 --dry-run
  scruffy lease swap 4242 4243 --request-id swap-4242-4243 --wait
  ```

  The replacement may already be attached or may be a dedicated Slurm hold
  that has yet to start. Swap waits for the replacement and checks capacity
  before draining the source. It moves jobs configured to checkpoint and
  retry, lets the others finish on the source, and detaches an attached
  source after the retries start on the replacement. It never cancels
  either Slurm hold. Run the controller with `serve --hub` if it needs to
  outlive both holds.

  To attach several dedicated holds and submit an ordinary workflow in one
  command, repeat `--hold`. Run this on a Slurm host with access to the
  queue root:

  ```bash
  scruffy submit-workflow workflow.json --hold 4242 --hold 4243
  ```

  For a launcher that already submits the workflow (for example Koochak),
  run `scruffy lease ensure 4242 4243` first, or call
  `scruffy.ensure_holds(queue_root, ["4242", "4243"])` from Python.
  Give the workflow one task per independent unit of work. Keep each task's
  GPU, CPU, memory, time limit and dependencies in its normal manifest.
  Scruffy uses the eligible capacity across the primary and attached holds
  as tasks become ready. A single multi-node task still has to fit within
  one allocation.

  List only holds dedicated to this queue. Scruffy checks that each new hold
  belongs to the Slurm user, is running with GPUs and time left, and has no
  ordinary steps. Slurm's batch and extern steps are allowed; Scruffy cannot
  tell what a batch script is running. Do not share a hold between controllers
  or run work outside Scruffy on it. Already attached holds keep their existing
  caps and project scope. New holds join the shared queue, not a reservation
  for one workflow. If a hold fails to attach, the workflow is not submitted;
  any holds that already attached stay attached. Repeating the command with
  the same workflow request ID does not duplicate the workflow.

- **Elastic leases** come from the main cluster when it has room. Describe the
  shapes Scruffy may request in a pools file (see
  [`examples/pools.json`](examples/pools.json)) and start the controller with
  `--pools`. Scruffy requests leases for ready work that cannot run on
  existing capacity. A timed CPU staging task can request a GPU lease while
  its GPU dependents wait for it.
- **Hub mode** runs a controller that owns no allocation at all, for example on
  a login or service node, and uses only leases:

  ```bash
  scruffy --root "$SCRUFFY_ROOT" serve --hub --pools pools.json
  ```

### Opt in to short leases

Copy [`examples/pools.json`](examples/pools.json). Set `projects` to the
projects that may use extra capacity, and check the partition, job QoS, GPU
type, and Slurm limits before enabling the file. The example permits up to
two one-node leases with eight H100s, 112 CPUs, and 1,280 GiB each. Each lease
lasts at most three hours and accepts jobs of at most one hour. The 48-GPU
limit counts running and pending Slurm jobs across the user account, except
jobs held in Slurm until someone releases them. It matches six eight-GPU nodes in this example; Slurm still enforces its own node
and account limits.

```bash
scruffy --root "$SCRUFFY_ROOT" serve --pools /shared/config/pools.json
```

Check the file against a queue first. This changes nothing and submits nothing:

```bash
scruffy --root "$SCRUFFY_ROOT" pools check pools.json --slurm
```

It counts the waiting jobs each pool would take and the reasons it refuses the
others: `names_nodes`, `time_limit_required`, `time_limit_too_long`,
`project_scope` or `request_cannot_fit`. A job with `allowed_nodes` never gets
a new lease. Use `exclude_nodes` to keep a job off some nodes instead. With
`--slurm`, the report also shows whether Slurm accepts the shape of each lease
and when it predicts a start.

Turn pools on, change them or turn them off on a running controller:

```bash
scruffy --root "$SCRUFFY_ROOT" pools set pools.json --wait
scruffy --root "$SCRUFFY_ROOT" pools off --wait
```

Running jobs are not touched. When a change removes a pool, its leases stop
accepting new jobs and return to Slurm after their last job finishes. The
change survives a restart with the same `--pools` argument, or with none if
there was none. A restart with a different pools file uses that file. A
controller older than these commands rejects them; `--wait` then exits with
status 1 and shows no `state`. Without `--pools` or `pools set`, Scruffy never
requests leases.

For each job, Scruffy tries the primary and attached holds before elastic
capacity, unless a valid `inherit_slot` hand-off applies. It reuses busy
elastic leases before idle ones when both fit the job. The example returns
an elastic lease after 60 seconds with no active jobs.
`idle_release_seconds` sets that interval; `0` releases an empty lease on the
next autoscaler pass. Scruffy never cancels the primary or attached holds.
On an orderly shutdown, Scruffy returns idle elastic leases and leaves active
steps for restart recovery.

With `start_within_seconds`, Scruffy checks the expected start with
`sbatch --test-only` and withdraws pending leases that miss the window.
Some clusters predict a start many hours away even with idle nodes. The pool
then never grows, and `pools check --slurm` reports `start_too_late`. Leave
`start_within_seconds` out there: a lease waits in the Slurm queue until a node
is free, and Scruffy withdraws it once no waiting job needs it.
Slurm QoS or association denials also withdraw a pending lease and back off
the pool for `backoff_seconds`. Scruffy counts a releasing lease against
the pool's `max_leases` and `max_gpus` until Slurm confirms it ended.
Use `scruffy leases` to see the job that triggered a request, the GPU budget,
and reasons for pending, releasing, and backed-off capacity. The autoscale
view separates queued jobs that fit no pool from jobs that fit but exceed
the available lease budget.

Time limits decide where work may run. A job with `--time-limit-seconds` fits
a lease only if it can finish, plus the pool's `time_margin_seconds`, before
the lease ends. An elastic pool can also set `max_job_time_seconds` to keep
long jobs on the primary or attached holds. Elastic workers have a
[Slurm step time limit](https://slurm.schedmd.com/srun.html) rounded up to the
next minute, so Slurm can enforce a limit even if the controller stops.
Scruffy still enforces the requested limit in seconds while it runs.
An untimed job may run on the primary allocation or on an
attached lease with more than `--drain-before-end-seconds` left, but never on
an elastic lease. A multi-node job must fit within one allocation.

When a lease ends under running work, a step that Slurm accounting reports
`COMPLETED` keeps its exit code, and every other job becomes `lost` with reason
`lease_ended`. Add `lease_ended` to a task's `recovery.retry_on` to get an
automatic successor. Elastic leases are `--no-requeue` and run
`python -m scruffy.lease_agent` as their placeholder batch step. The agent ends
the allocation only once the controller's heartbeat has been stale for
`heartbeat_timeout_seconds` and no worker step is live, so a crashed hub does
not strand GPUs.

Leases have no GPU health monitor of their own. The primary deadline stops
new launches on the primary only. A hub restart pauses all launches until
`scruffy resume`.

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python -m compileall -q src tests
python -m ruff check src tests
```

`benchmarks/state_scaling.py` builds a production-shaped root (about 8,500
jobs, 7,455 of them stale artifact waiters) and reports snapshot size,
`status`/`summary` latency, snapshot writes per batch of cancel commands, and
the ticks needed to shrink the root. Point `PYTHONPATH` at another release's
`src` to compare:

```bash
PYTHONPATH=src python benchmarks/state_scaling.py
```

The local launcher exercises one-node lifecycle behavior without Slurm or GPUs:

```bash
scruffy --root /tmp/scruffy serve \
  --launcher local --inventory examples/local-inventory.json
```
