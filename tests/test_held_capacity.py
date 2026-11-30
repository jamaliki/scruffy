import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from scruffy import ensure_holds
from scruffy.cli import main
from scruffy.client import validate_workflow
from scruffy.slurm import SlurmJobObservation, SlurmStep
from scruffy.storage import utc_now


def _state():
    return {
        "allocation": {
            "launcher": "slurm",
            "state": "running",
            "heartbeat_at": utc_now(),
            "slurm_job_id": "4000",
        },
        "leases": {},
    }


def _lease(job_id):
    return {"slurm_job_id": job_id, "lease_id": f"lease-{job_id}", "state": "running"}


def _job(job_id, *, state="RUNNING", gpus=8, remaining=1200):
    return SlurmJobObservation(
        job_id, "dedicated-hold", state, end_at=time.time() + remaining, gpus=gpus
    )


def _workflow():
    return {
        "request_id": "test-workflow",
        "workflow_id": "test-workflow",
        "project_id": "project-a",
        "tasks": [
            {
                "task_id": "task",
                "argv": ["true"],
                "cwd": "/project",
                "resources": {
                    "nodes": 1,
                    "gpus_per_node": 2,
                    "cpus_per_node": 1,
                    "memory_gb_per_node": 1,
                },
            }
        ],
    }


class HeldCapacityTests(unittest.TestCase):
    def test_ensures_new_holds_once_and_reuses_primary_and_attached(self):
        before = _state()
        before["leases"]["lease-5000"] = _lease("5000")
        after = _state()
        after["leases"] = {f"lease-{job_id}": _lease(job_id) for job_id in ("5000", "5001", "5002")}
        with (
            mock.patch("scruffy.held_capacity.status", side_effect=(before, after)),
            mock.patch(
                "scruffy.held_capacity.user_jobs", return_value=[_job("5001"), _job("5002")]
            ),
            mock.patch(
                "scruffy.held_capacity.live_steps",
                side_effect=lambda job_id: (SlurmStep(f"{job_id}.batch", "batch", "gpu-1"),),
            ) as live,
            mock.patch(
                "scruffy.held_capacity.attach_lease", return_value={"request_id": "ack"}
            ) as attach,
            mock.patch(
                "scruffy.held_capacity.wait_for_command",
                side_effect=[
                    {"outcome": {"state": "attached", "lease_id": "lease-5001"}},
                    {"outcome": {"state": "attached", "lease_id": "lease-5002"}},
                ],
            ) as wait,
        ):
            result = ensure_holds(Path("/queue"), ["4000", "5000", "5001", "5002", "5001"])
        self.assertEqual(
            [r["state"] for r in result], ["primary", "already_attached", "attached", "attached"]
        )
        self.assertEqual(live.call_args_list, [mock.call("5001"), mock.call("5002")])
        self.assertEqual(
            attach.call_args_list, [mock.call(Path("/queue"), job) for job in ("5001", "5002")]
        )
        self.assertEqual(wait.call_count, 2)
        self.assertLessEqual(wait.call_args.kwargs["timeout"], 60)

    def test_checks_every_hold_before_sending_commands(self):
        with (
            mock.patch("scruffy.held_capacity.status", return_value=_state()),
            mock.patch(
                "scruffy.held_capacity.user_jobs", return_value=[_job("5001"), _job("5002")]
            ),
            mock.patch(
                "scruffy.held_capacity.live_steps",
                side_effect=[
                    (),
                    (SlurmStep("5002.0", "work", "gpu-2"),),
                ],
            ),
            mock.patch("scruffy.held_capacity.attach_lease") as attach,
            self.assertRaisesRegex(ValueError, "active Slurm steps"),
        ):
            ensure_holds(Path("/queue"), ["5001", "5002"])
        attach.assert_not_called()

    def test_rejects_unowned_pending_gpu_free_and_expired_holds(self):
        for jobs in (
            [],
            [_job("5001", state="PENDING")],
            [_job("5001", gpus=0)],
            [_job("5001", remaining=-1)],
        ):
            with (
                self.subTest(jobs=jobs),
                mock.patch("scruffy.held_capacity.status", return_value=_state()),
                mock.patch("scruffy.held_capacity.user_jobs", return_value=jobs),
                mock.patch("scruffy.held_capacity.attach_lease") as attach,
                self.assertRaisesRegex(ValueError, "owned, running GPU allocation"),
            ):
                ensure_holds(Path("/queue"), ["5001"])
            attach.assert_not_called()

    def test_rejects_stale_or_wrong_project_without_slurm_calls(self):
        state = _state()
        state["leases"]["lease-5001"] = {**_lease("5001"), "projects": ["project-b"]}
        with (
            mock.patch("scruffy.held_capacity.status", return_value=state),
            mock.patch("scruffy.held_capacity.user_jobs") as jobs,
        ):
            with self.assertRaisesRegex(ValueError, "does not allow project"):
                ensure_holds(Path("/queue"), ["5001"], project_id="project-a")
            state["allocation"]["heartbeat_at"] = "2000-01-01T00:00:00+00:00"
            with self.assertRaisesRegex(ValueError, "live Slurm controller"):
                ensure_holds(Path("/queue"), ["5002"])
            jobs.assert_not_called()

    def test_running_lease_defers_primary_only_fit_check_to_controller(self):
        state = _state()
        state["nodes"] = {
            "p": {"capacity": {"name": "p", "gpu_ids": [0], "cpus": 8, "memory_gb": 16}}
        }
        with mock.patch("scruffy.client.load_state", return_value=state):
            with self.assertRaisesRegex(ValueError, "cannot fit this allocation"):
                validate_workflow(Path("/queue"), **_workflow())
            state["leases"]["lease-5001"] = _lease("5001")
            self.assertTrue(validate_workflow(Path("/queue"), **_workflow())["valid"])

    def test_lease_ensure_cli_accepts_multiple_holds(self):
        with (
            mock.patch("scruffy.cli.ensure_holds", return_value=[]) as ensure,
            mock.patch("scruffy.cli._json") as output,
        ):
            self.assertEqual(
                main(
                    [
                        "--root",
                        "/queue",
                        "lease",
                        "ensure",
                        "5001",
                        "5002",
                        "--project",
                        "project-a",
                        "--timeout",
                        "17",
                    ]
                ),
                0,
            )
        ensure.assert_called_once_with(
            Path("/queue"), ["5001", "5002"], project_id="project-a", timeout=17
        )
        output.assert_called_once_with({"holds": []})

    def test_workflow_cli_waits_for_holds_and_preserves_workflow_identity(self):
        events = mock.Mock()
        events.ensure.return_value = [{"slurm_job_id": "5001", "state": "attached"}]
        events.submit.return_value = {"state": "submitted", "submission_id": "original-id"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "workflow.json"
            file.write_text(json.dumps(_workflow()), encoding="utf-8")
            argv = ["--root", str(root), "submit-workflow", str(file), "--hold", "5001"]
            with (
                mock.patch("scruffy.cli.ensure_holds", events.ensure),
                mock.patch("scruffy.cli.submit_workflow", events.submit),
                mock.patch("scruffy.cli._json") as output,
            ):
                self.assertEqual(main(argv), 0)
                self.assertEqual([call[0] for call in events.mock_calls], ["ensure", "submit"])
                events.ensure.assert_called_once_with(
                    root, ["5001"], project_id="project-a", timeout=60
                )
                events.submit.assert_called_once_with(root, **_workflow())
                self.assertEqual(output.call_args.args[0]["submission_id"], "original-id")

                events.reset_mock()
                events.ensure.side_effect = TimeoutError("timed out attaching hold")
                self.assertEqual(main(argv), 2)
                self.assertEqual([call[0] for call in events.mock_calls], ["ensure"])

                file.write_text(json.dumps({**_workflow(), "tasks": []}), encoding="utf-8")
                events.reset_mock()
                self.assertEqual(main(argv), 2)
                self.assertEqual(events.mock_calls, [])
