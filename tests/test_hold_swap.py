from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from scruffy.client import change_hold_placement, request_evacuation, swap_holds, wait_for_evacuation
from scruffy.controller import _advance_evacuation, _ingest_commands, _initialize_controller
from scruffy.hold_swap import plan_retry_placements
from scruffy.lease_runtime import advance_releases
from scruffy.leases import format_time
from scruffy.lifecycle import schedule
from scruffy.models import Assignment, NodeInventory, NodeReservation, ResourceRequest
from scruffy.slurm import AllocationIncarnation, SlurmJobObservation, SlurmStep
from scruffy.state import commit_snapshot
from scruffy.storage import list_commands, load_state, read_events
from scruffy.summary import explain_job


class HoldSwapTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "queue"
        self.node = NodeInventory("primary-node", tuple(range(8)), 112, 1280)
        self.controller = _initialize_controller(
            root=self.root, inventory=(self.node,), launcher="local",
            allocation_id="100", slurm_job_id=None, poll_interval=0.1, cancel_grace=0,
            gpu_health_mode="off",
        )
        self.addCleanup(self.controller.journal.close)
        self.controller.launcher = "slurm"
        self.controller.state["allocation"].update(launcher="slurm", slurm_job_id="100")
        self.add_hold("old", "101")
        self.add_hold("new", "102")
        self.request = ResourceRequest(1, 8, 112, 1280, time_limit_seconds=3600)

    def add_hold(self, name, slurm_id):
        node = NodeInventory(name + "-node", tuple(range(8)), 112, 1280)
        incarnation = AllocationIncarnation(slurm_id, 0, (node,))
        lease = {
            "kind": "attached", "lease_id": name, "slurm_job_id": slurm_id, "state": "running",
            "inventory": [node.to_dict()], "incarnation": incarnation.to_dict(),
            "end_at": format_time(time.time() + 7200),
        }
        self.controller.state["leases"][name] = lease
        return lease, incarnation

    def train(self):
        old = self.controller.state["leases"]["old"]
        incarnation = AllocationIncarnation.from_dict(old["incarnation"])
        job = {
            "id": "training", "state": "running", "name": "training", "attempt": 1,
            "argv": ["train"], "cwd": str(self.root.parent), "project_id": "training-project",
            "workflow_id": "train-flow", "task_id": "train", "launch_token": "train-token",
            "allocation_incarnation_sha256": incarnation.fingerprint_sha256,
            "request": self.request.to_dict(), "deadline_at": format_time(time.time() + 3600),
            "assignment": Assignment(
                "training", self.request, (NodeReservation("old-node", tuple(range(8)), 112, 1280),),
                lease_id="old",
            ).to_dict(),
            "recovery": {"max_attempts": 3, "retry_on": ["evacuated"],
                         "evacuation": {"signal": "USR1", "grace_seconds": 600}},
        }
        old["end_at"] = format_time(time.time() + 600)
        self.controller.state["jobs"][job["id"]] = job
        return job

    def launch_without_slurm(self):
        def start(_controller, job, assignment):
            job.update(state="running", assignment=assignment.to_dict())

        with mock.patch("scruffy.lifecycle.start_job", side_effect=start) as launch:
            schedule(self.controller)
        return [(call.args[1]["id"], call.args[2].lease_id) for call in launch.call_args_list]

    def test_swap_preserves_unrelated_launches_and_recovers_one_pinned_retry(self):
        job = self.train()
        commit_snapshot(self.controller)
        preview = swap_holds(self.root, "101", "102", dry_run=True)
        self.assertEqual(("ready", ["training"]), (preview["state"], preview["move"]))
        self.assertEqual([], list_commands(self.root))
        self.assertFalse(self.controller.state["leases"]["old"].get("draining", False))
        swap_holds(self.root, "101", "102", request_id="move")
        _ingest_commands(self.controller)
        _advance_evacuation(self.controller)
        self.assertTrue(self.controller.state["leases"]["old"]["draining"])
        self.assertFalse(self.controller.state["draining"])
        with (
            mock.patch("scruffy.controller.live_steps", return_value=[
                SlurmStep("101.8", "train-token", "old-node"),
            ]),
            mock.patch("scruffy.controller.signal_step") as signal,
        ):
            _advance_evacuation(self.controller)
        signal.assert_called_once_with("101", "101.8", "USR1")
        self.controller.state["jobs"]["unrelated"] = {
            "id": "unrelated", "state": "queued", "request": self.request.to_dict(),
        }
        self.assertEqual([("unrelated", None)], self.launch_without_slurm())
        operation = self.controller.state["evacuation"]
        operation["targets"]["training"]["outcome"] = "checkpointed"
        job.update(state="failed", reason="evacuated", assignment=None)
        _advance_evacuation(self.controller)
        self.controller.state = load_state(self.root)
        operation = self.controller.state["evacuation"]
        self.assertEqual("placing", operation["state"])
        retry = operation["targets"]["training"]["successor_job_id"]
        swap_holds(self.root, "101", "102", request_id="move")
        _ingest_commands(self.controller)
        self.assertEqual([(retry, "new")], self.launch_without_slurm())
        _advance_evacuation(self.controller)
        self.assertEqual("releasing_source", self.controller.state["evacuation"]["state"])
        advance_releases(self.controller)
        _advance_evacuation(self.controller)
        self.assertEqual("complete", wait_for_evacuation(self.root, "move", timeout=0)["state"])
        self.assertEqual("ended", self.controller.state["leases"]["old"]["state"])
        self.assertEqual(1, sum(event["kind"] == "job.recovery_linked" for event in read_events(self.root)))

    def test_pending_replacement_does_not_drain_or_signal_source(self):
        self.train()
        swap_holds(self.root, "101", "103", request_id="pending")
        _ingest_commands(self.controller)
        with mock.patch("scruffy.controller.lease_job", return_value=SlurmJobObservation(
            "103", "successor", "PENDING"
        )):
            _advance_evacuation(self.controller)
        self.assertEqual("awaiting_hold", self.controller.state["evacuation"]["state"])
        self.assertFalse(self.controller.state["leases"]["old"].get("draining", False))
        self.assertFalse(self.controller.state["draining"])

    def test_swap_attaches_ready_replacement_with_source_project_scope(self):
        self.train()
        state = self.controller.state
        hold = state["leases"].pop("new")
        state["leases"]["old"]["projects"] = ["training-project"]
        swap_holds(self.root, "101", "102", request_id="attach")
        _ingest_commands(self.controller)

        def attach(controller, command):
            self.assertEqual({"slurm_job_id": "102", "projects": ["training-project"]}, command)
            controller.state["leases"]["new"] = {**hold, "projects": command["projects"]}
            return {"state": "attached"}

        with (
            mock.patch("scruffy.controller.lease_job", return_value=SlurmJobObservation(
                "102", "successor", "RUNNING"
            )),
            mock.patch("scruffy.controller.check_idle_holds") as check,
            mock.patch("scruffy.controller.attach_lease", side_effect=attach),
        ):
            _advance_evacuation(self.controller)
        check.assert_called_once_with(["102"])
        self.assertEqual("new", state["evacuation"]["retry_lease_id"])
        self.assertTrue(state["leases"]["old"]["draining"])

    def test_retry_priority_cannot_change_the_nodes_chosen_in_preflight(self):
        state = self.controller.state
        replacement = state["leases"]["new"]
        replacement["inventory"].append(NodeInventory("new-node2", tuple(range(8)), 112, 1280).to_dict())
        big = ResourceRequest(1, 8, 112, 1280, allowed_nodes=("new-node",)).to_dict()
        small = ResourceRequest(1, 1, 4, 10).to_dict()
        slots, blockers = plan_retry_placements(
            state, replacement, [{"id": "big", "request": big}, {"id": "small", "request": small}],
            time.time(), None,
        )
        self.assertEqual([], blockers)
        self.assertEqual({"big": ["new-node"], "small": ["new-node2"]}, slots)
        for job, request, priority in (("big", big, 0), ("small", small, 10)):
            state["jobs"][f"retry-{job}"] = {
                "id": f"retry-{job}", "state": "queued", "request": request, "priority": priority,
                "predecessor_job_id": job, "retry_lease_id": "new",
            }
        state["evacuation"] = {
            "state": "placing", "swap": True, "retry_lease_id": "new", "plan": {"retry_nodes": slots},
            "targets": {job: {"successor_job_id": f"retry-{job}"} for job in ("big", "small")},
        }
        self.assertEqual([("retry-small", "new"), ("retry-big", "new")], self.launch_without_slurm())
        assignment = state["jobs"]["retry-small"]["assignment"]
        self.assertEqual("new-node2", assignment["reservations"][0]["node"])
        self.assertEqual(small, assignment["request"])

    def test_deadline_and_lease_fit_match_explain(self):
        state = self.controller.state
        state["allocation"]["deadline_at"] = format_time(time.time() + 600)
        state["jobs"]["queued"] = {"id": "queued", "state": "queued", "request": self.request.to_dict()}
        change_hold_placement(self.root, "101", draining=True)
        _ingest_commands(self.controller)
        options = {o["slurm_job_id"]: o for o in explain_job(state, "queued")["placement_options"]}
        self.assertEqual("insufficient_hold_time", options["100"]["reason"])
        self.assertEqual("hold_draining", options["101"]["reason"])
        self.assertTrue(options["102"]["fits"])
        self.assertEqual([("queued", "new")], self.launch_without_slurm())

    def test_scoped_evacuation_does_not_clear_a_queue_drain(self):
        self.train()
        self.controller.state["draining"] = True
        request_evacuation(self.root, source_hold="101", request_id="evacuation")
        _ingest_commands(self.controller)
        self.assertTrue(self.controller.state["draining"])
        self.assertTrue(self.controller.state["leases"]["old"]["draining"])

    def test_reject_evacuation_if_selected_job_is_on_another_hold(self):
        self.train()
        request_evacuation(self.root, source_hold="102", job_id="training", request_id="wrong-hold")
        _ingest_commands(self.controller)
        outcome = wait_for_evacuation(self.root, "wrong-hold", timeout=0)
        self.assertEqual("rejected", outcome["state"])
        self.assertFalse(self.controller.state["leases"]["new"].get("draining", False))

    def test_swap_reports_expired_source_while_replacement_is_pending(self):
        self.train()
        swap_holds(self.root, "101", "103", request_id="expired")
        _ingest_commands(self.controller)
        self.controller.state["leases"]["old"]["end_at"] = format_time(time.time() - 1)
        with mock.patch("scruffy.controller.lease_job") as lookup:
            _advance_evacuation(self.controller)
        lookup.assert_not_called()
        outcome = wait_for_evacuation(self.root, "expired", timeout=0)
        self.assertEqual("partial", outcome["state"])
        self.assertIn("source hold expired", outcome["reason"])

    def test_swap_reports_lost_job_left_to_finish_on_source(self):
        job = self.train()
        job["recovery"] = None
        swap_holds(self.root, "101", "102", request_id="lost")
        _ingest_commands(self.controller)
        _advance_evacuation(self.controller)
        _advance_evacuation(self.controller)
        _advance_evacuation(self.controller)
        self.assertEqual("placing", self.controller.state["evacuation"]["state"])
        job.update(state="lost", reason="lease_ended")
        _advance_evacuation(self.controller)
        outcome = wait_for_evacuation(self.root, "lost", timeout=0)
        self.assertEqual("partial", outcome["state"])
        self.assertIn("did not finish successfully", outcome["reason"])
