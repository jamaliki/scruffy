from __future__ import annotations

import tempfile
import time
import unittest
from contextlib import ExitStack
from dataclasses import replace
from itertools import count
from pathlib import Path
from unittest import mock

from scruffy.client import attach_lease, leases, submit_workflow
from scruffy.controller import _apply_tick, _initialize_controller, _serve
from scruffy.lease_runtime import plan_and_apply_leases
from scruffy.leases import format_time, load_lease_settings
from scruffy.lifecycle import schedule
from scruffy.models import NodeInventory, ResourceRequest
from scruffy.slurm import AllocationIncarnation, SlurmJobObservation, SlurmStep
from scruffy.state import group_commit
from scruffy.storage import load_state


def node(name):
    return NodeInventory(name, tuple(range(8)), 112, 1280)


def task(root, name, gpus, cpus, memory, seconds, needs=()):
    return {
        "task_id": name,
        "argv": ["true"],
        "cwd": str(root),
        "resources": ResourceRequest(1, gpus, cpus, memory, time_limit_seconds=seconds).to_dict(),
        "needs": [{"task_id": dependency, "condition": "succeeded"} for dependency in needs],
    }


class AutoscalingWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        enter = contexts.enter_context
        self.root = Path(enter(tempfile.TemporaryDirectory())) / "queue"
        self.wall = time.time()
        self.monotonic = 1000.0
        self.pids = count(1000)
        self.lease_ids = count(701)
        enter(mock.patch("time.time", side_effect=lambda: self.wall))
        enter(mock.patch("time.monotonic", side_effect=lambda: self.monotonic))
        enter(
            mock.patch("scruffy.lease_runtime.utc_now", side_effect=lambda: format_time(self.wall))
        )
        self.slurm = {
            job_id: SlurmJobObservation(
                job_id, "held", "RUNNING", gpus=16, end_at=self.wall + 21600
            )
            for job_id in ("100", "200")
        }
        self.inventories = {"100": (node("p1"), node("p2")), "200": (node("a1"), node("a2"))}
        enter(
            mock.patch(
                "scruffy.lease_runtime.user_jobs", side_effect=lambda: tuple(self.slurm.values())
            )
        )
        enter(mock.patch("scruffy.lease_runtime.lease_job", self.slurm.__getitem__))
        enter(
            mock.patch("scruffy.lease_runtime.discover_slurm_allocation", side_effect=self.discover)
        )
        enter(mock.patch("scruffy.slurm_runtime.live_steps", side_effect=self.steps))
        enter(mock.patch("scruffy.lifecycle._runtime_placement_authority", return_value=[]))
        self.launch = enter(
            mock.patch("scruffy.lifecycle.subprocess.Popen", side_effect=self.process)
        )
        enter(
            mock.patch(
                "scruffy.lease_runtime.probe_lease_start", side_effect=lambda argv: self.wall
            )
        )
        self.submit = enter(
            mock.patch("scruffy.lease_runtime.submit_lease", side_effect=self.submit_lease)
        )
        self.cancel = enter(
            mock.patch("scruffy.lease_runtime.cancel_lease", side_effect=self.slurm.pop)
        )
        settings = load_lease_settings(
            Path(__file__).resolve().parents[1] / "examples" / "pools.json"
        )
        self.controller = _initialize_controller(
            root=self.root,
            inventory=self.inventories["100"],
            launcher="slurm",
            allocation_id="100",
            slurm_job_id="100",
            allocation_incarnation=self.discover("100")[1],
            poll_interval=0.1,
            cancel_grace=0,
            gpu_health_mode="off",
            lease_settings=replace(settings, observe_interval_seconds=1),
        )
        self.addCleanup(self.controller.journal.close)
        attach_lease(self.root, "200", request_id="attach-hold")
        self.tick()
        self.submit_flow(
            "train", [task(self.root, f"train-{i}", 8, 112, 1280, None) for i in range(4)]
        )
        self.tick()

    def discover(self, slurm_job_id, **caps):
        inventory = self.inventories[slurm_job_id]
        return {item.name: item for item in inventory}, AllocationIncarnation(
            slurm_job_id, 0, inventory
        )

    def steps(self, slurm_job_id):
        steps = []
        for job_id, running in self.controller.running.items():
            job = self.controller.state["jobs"][job_id]
            lease = self.controller.state["leases"].get(job.get("lease_id"))
            allocation = lease["slurm_job_id"] if lease else "100"
            if allocation == slurm_job_id and running.process.poll() is None:
                steps.append(
                    SlurmStep(
                        f"{allocation}.{running.process.pid}",
                        job["launch_token"],
                        job["assignment"]["reservations"][0]["node"],
                    )
                )
        return tuple(steps)

    def process(self, *args, **kwargs):
        return mock.Mock(pid=next(self.pids), poll=mock.Mock(return_value=None))

    def submit_lease(self, argv):
        job_id = str(next(self.lease_ids))
        name = next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--job-name="))
        self.inventories[job_id] = (node(f"burst-{job_id}"),)
        self.slurm[job_id] = SlurmJobObservation(job_id, name, "PENDING", gpus=8)
        return job_id

    def grant(self, job_id):
        self.slurm[job_id] = replace(self.slurm[job_id], state="RUNNING", end_at=self.wall + 10800)
        self.tick()

    def tick(self, seconds=5):
        self.wall += seconds
        self.monotonic += seconds
        _apply_tick(self.controller)
        schedule(self.controller)
        with group_commit(self.controller):
            plan_and_apply_leases(self.controller)

    def submit_flow(self, name, tasks):
        return submit_workflow(
            self.root, request_id=name, workflow_id=name, project_id=name, tasks=tasks
        )

    def flow(self, name):
        return {
            job["task_id"]: job
            for job in self.controller.state["jobs"].values()
            if job["workflow_id"] == name
        }

    def finish(self, jobs):
        self.tick()
        for job in jobs:
            self.controller.running[job["id"]].process.poll.return_value = 0
        self.tick()

    def queue_stage(self):
        self.submit_flow("readout", [task(self.root, "stage", 0, 2, 16, 900)])
        self.tick()

    def test_cpu_stage_starts_a_burst_and_one_workflow_uses_it(self) -> None:
        self.assertEqual(4, len(self.controller.running))
        samples = [f"sample-{i}" for i in range(9)]
        tasks = [task(self.root, "stage", 0, 2, 16, 900)]
        tasks += [task(self.root, name, 1, 14, 128, 3600, ("stage",)) for name in samples]
        tasks += [task(self.root, "score", 1, 14, 128, 600, samples)]
        tasks += [task(self.root, "summary", 0, 2, 16, 300, ("score",))]
        self.submit_flow("readout", tasks)
        self.tick()
        flow = self.flow("readout")
        self.assertEqual("queued", flow["stage"]["state"])
        self.assertTrue(all(flow[name]["state"] == "blocked" for name in samples))
        self.submit.assert_called_once()
        self.assertIn("--time=0-03:00:00", self.submit.call_args.args[0])
        self.assertIn("--gpus-per-node=h100:8", self.submit.call_args.args[0])
        elastic = next(item for item in leases(self.root)["live"] if item["kind"] == "elastic")
        self.assertEqual(flow["stage"]["id"], elastic["trigger_job_id"])
        self.tick()
        self.submit.assert_called_once()
        self.grant("701")
        self.assertEqual("starting", flow["stage"]["state"])
        self.assertIn("--time=15", self.launch.call_args.args[0])
        self.finish([flow["stage"]])
        flow = self.flow("readout")
        self.assertEqual(8, sum(flow[name]["state"] == "starting" for name in samples))
        self.assertIn("--time=60", self.launch.call_args.args[0])
        self.assertEqual(2, self.submit.call_count)
        self.grant("702")
        self.finish([flow[name] for name in samples])
        self.finish([flow["score"]])
        self.finish([flow["summary"]])
        self.assertEqual({"succeeded"}, {job["state"] for job in self.flow("readout").values()})
        self.assertTrue(self.submit_flow("readout", tasks)["deduplicated"])

        self.tick(60)
        self.assertCountEqual([mock.call("701"), mock.call("702")], self.cancel.call_args_list)
        self.assertEqual({"100", "200"}, self.slurm.keys())
        self.tick()
        self.tick()
        self.assertEqual({"idle"}, {item["reason"] for item in leases(self.root)["recent_ended"]})

    def test_running_and_pending_slurm_jobs_consume_the_gpu_budget(self) -> None:
        self.slurm["300"] = SlurmJobObservation("300", "unrelated", "PENDING", gpus=16)
        self.submit_flow(
            "readout",
            [task(self.root, "stage", 0, 2, 16, 900), task(self.root, "long", 1, 14, 128, 3601)],
        )
        self.tick()
        self.submit.assert_not_called()
        self.assertEqual("queued", self.flow("readout")["stage"]["state"])
        self.assertEqual(
            {
                "enabled_pools": ["h100-3h"],
                "max_total_gpus": 48,
                "committed_gpus": 48,
                "growth_blocked": None,
                "unplaced_jobs": 1,
                "ineligible_jobs": 1,
            },
            leases(self.root)["autoscale"],
        )

    def test_slurm_node_quota_withdraws_the_request_and_backs_off(self) -> None:
        self.queue_stage()
        self.slurm["701"] = replace(self.slurm["701"], reason="QOSMaxNodePerUserLimit")
        self.tick()
        self.cancel.assert_called_once_with("701")
        self.tick(60)
        self.submit.assert_called_once()
        status = leases(self.root)
        self.assertEqual(
            "limit_saturated:QOSMaxNodePerUserLimit", status["pools"]["h100-3h"]["reason"]
        )

    def test_disabled_pool_drains_work_before_returning_capacity(self) -> None:
        self.queue_stage()
        self.grant("701")
        self.controller.lease_settings = None
        self.tick(90)
        status = leases(self.root)
        self.assertIsNone(status["autoscale"])
        elastic = next(item for item in status["live"] if item["kind"] == "elastic")
        self.assertEqual(("releasing", "pool_disabled"), (elastic["state"], elastic["reason"]))
        self.cancel.assert_not_called()
        self.finish([self.flow("readout")["stage"]])
        self.cancel.assert_called_once_with("701")
        self.assertEqual({"100", "200"}, self.slurm.keys())

    def test_free_attached_capacity_allows_an_elastic_lease_to_go_idle(self) -> None:
        self.queue_stage()
        self.grant("701")
        self.finish([self.flow("readout")["stage"]])
        attached_worker = next(job for job in self.flow("train").values() if job.get("lease_id"))
        self.finish([attached_worker])
        submit_workflow(
            self.root,
            request_id="followup",
            workflow_id="followup",
            project_id="readout",
            tasks=[task(self.root, "score", 1, 14, 128, 600)],
        )
        self.tick()
        self.assertIn("--jobid=200", self.launch.call_args.args[0])
        self.tick(60)
        self.cancel.assert_called_once_with("701")

    def test_failed_cancel_retries_after_the_release_is_durable(self) -> None:
        self.queue_stage()
        self.grant("701")
        self.finish([self.flow("readout")["stage"]])

        def fail_once(job_id):
            saved = load_state(self.root)["leases"][self.slurm[job_id].name]
            self.assertEqual("releasing", saved["state"])
            if self.cancel.call_count == 1:
                raise OSError("scancel unavailable")
            self.slurm.pop(job_id)

        self.cancel.side_effect = fail_once
        self.tick(60)
        self.tick(59)
        self.cancel.assert_called_once_with("701")
        self.tick(1)
        self.assertEqual([mock.call("701"), mock.call("701")], self.cancel.call_args_list)

    def test_reused_slurm_id_is_never_cancelled(self) -> None:
        self.queue_stage()
        self.controller.lease_settings = None
        self.slurm["701"] = SlurmJobObservation("701", "user-hold", "RUNNING", gpus=8)
        self.tick(60)
        self.cancel.assert_not_called()
        self.assertEqual("slurm_job_changed", leases(self.root)["recent_ended"][0]["reason"])

    def test_shutdown_returns_idle_elastic_capacity_without_waiting(self) -> None:
        self.queue_stage()
        self.grant("701")
        self.finish([self.flow("readout")["stage"]])
        self.controller.stopping = True
        _serve(self.controller)
        self.cancel.assert_called_once_with("701")
        self.assertEqual({"100", "200"}, self.slurm.keys())
