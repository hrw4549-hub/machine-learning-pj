"""Local CPU-only checks for the one-shot deliverable orchestration."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


completion = load_script("complete_optimization.py")
runner = load_script("run_optimization.py")


class CompletionPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="pj7_completion_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.campaign = {"started_epoch": time.time(), "deadline_epoch": time.time() + 3600,
                         "max_job_seconds": 43200}
        self.receipt = {"pid": 12345, "script": str(self.root / "scripts/launch_optimization.ps1"),
                        "started_utc": "2026-11-09T11:02:58.7122258Z"}
        self.identity = {"pid": 12345, "name": "powershell.exe", "created_utc": "2026-11-09T11:02:58.6000000Z",
            "command_line": f'powershell.exe -NoProfile -File "{self.receipt["script"]}"'}

    def write_json(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_exact_six_commands_never_launch_the_campaign(self):
        output = self.root / "result.zip"
        commands = completion.planned_commands(self.root, output)
        self.assertEqual([row["name"] for row in commands],
                         ["training_curves", "report", "evidence_audit", "demo_replay", "package", "verify_archive"])
        self.assertTrue(all(".venv-repro" in row["command"][0] for row in commands))
        text = json.dumps(commands)
        self.assertNotIn("launch_optimization", text)
        self.assertNotIn("run_optimization", text)
        self.assertNotIn("src.train", text)
        self.assertEqual(commands[-1]["command"][-2:], ["--verify-archive", str(output)])

    def test_dry_run_reads_only_campaign_and_writes_nothing(self):
        self.write_json("optimization/campaign.json", self.campaign)
        before = sorted(self.root.rglob("*"))
        original = completion.read_hashed
        def guarded_read(path):
            self.assertEqual(Path(path).name, "campaign.json")
            return original(path)
        with mock.patch.object(completion, "read_hashed", side_effect=guarded_read), \
                mock.patch.object(completion, "read", side_effect=AssertionError("No other JSON reads in dry-run")), \
                mock.patch.object(completion.subprocess, "Popen", side_effect=AssertionError("No subprocess in dry-run")), \
                redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(completion.main(["--root", str(self.root), "--dry-run", "--wait-launcher", "not-read.json"]), 0)
        result = json.loads(stream.getvalue())
        self.assertFalse(result["sealed_outcomes_opened"])
        self.assertEqual(len(result["commands"]), 6)
        self.assertEqual(before, sorted(self.root.rglob("*")))

    def test_incomplete_registry_blocks_even_reading_partial_status(self):
        self.write_json("optimization/run_registry.json", {"complete": False})
        original = completion.read
        def guarded_read(path):
            self.assertEqual(Path(path).name, "run_registry.json")
            return original(path)
        with mock.patch.object(completion, "read", side_effect=guarded_read):
            with self.assertRaisesRegex(RuntimeError, "registry is incomplete"):
                completion.final_gate(self.root)

    def test_stage_and_active_job_both_gate_finalization(self):
        self.write_json("optimization/run_registry.json", {"complete": True})
        for status in ({"stages": {"final": {"status": "running"}}},
                       {"stages": {"final": {"status": "complete"}}, "active_job": "still_running"}):
            self.write_json("optimization/status.json", status)
            with self.assertRaisesRegex(RuntimeError, "incomplete or a campaign job"):
                completion.final_gate(self.root)
        self.write_json("optimization/status.json", {"stages": {"final": {"status": "complete"}}, "active_job": None})
        self.assertEqual(set(completion.final_gate(self.root)), {"registry_sha256", "status_sha256"})

    def test_waits_only_for_exact_launcher_and_records_its_exit(self):
        record, saves = {}, []
        with mock.patch.object(completion, "process_identity", side_effect=[self.identity, None]), \
                mock.patch.object(completion.time, "sleep") as sleep:
            completion.wait_launcher(self.root, self.receipt, self.campaign["deadline_epoch"], record,
                                     lambda: saves.append(record["status"]))
        self.assertEqual(saves, ["waiting", "exited"])
        self.assertLessEqual(sleep.call_args.args[0], 5)
        self.assertEqual(record["identity"], self.identity)

    def test_wrong_script_or_start_time_is_rejected(self):
        for change in ({"created_utc": "2026-11-09T12:00:00Z"},
                       {"command_line": 'powershell.exe -File "elsewhere.ps1"'}, {"name": "python.exe"}):
            with self.subTest(change=change):
                with self.assertRaisesRegex(RuntimeError, "does not match"):
                    completion.validate_launcher(self.root, self.receipt, dict(self.identity, **change))

    def test_pid_reuse_during_wait_fails_without_launching_commands(self):
        changed = dict(self.identity, created_utc="2026-11-09T12:00:00Z")
        with mock.patch.object(completion, "process_identity", side_effect=[self.identity, changed]), \
                mock.patch.object(completion.time, "sleep"), \
                mock.patch.object(completion.subprocess, "Popen", side_effect=AssertionError("Must not launch")):
            with self.assertRaisesRegex(RuntimeError, "PID identity changed"):
                completion.wait_launcher(self.root, self.receipt, self.campaign["deadline_epoch"], {}, lambda: None)

    def test_waiting_stops_at_original_deadline(self):
        with mock.patch.object(completion, "process_identity", return_value=self.identity), \
                mock.patch.object(completion.time, "sleep"), \
                mock.patch.object(completion, "ensure_budget", side_effect=[10, 10, 10, TimeoutError("deadline")]):
            with self.assertRaisesRegex(TimeoutError, "deadline"):
                completion.wait_launcher(self.root, self.receipt, 123, {}, lambda: None)

    def test_os_lock_rejects_duplicate_completion_instance(self):
        lock = self.root / ".completion.lock"
        with runner.campaign_lock(lock):
            with self.assertRaises(OSError):
                with runner.campaign_lock(lock):
                    self.fail("Duplicate completion acquired the OS lock")

    def test_failed_subprocess_keeps_log_and_nonzero_status(self):
        row = {"name": "failure_fixture", "command": [sys.executable, "-c", "print('fixture failure'); raise SystemExit(7)"]}
        with self.assertRaisesRegex(RuntimeError, "exited 7"):
            completion.run_step(self.root, row, self.root, self.campaign, lambda: None)
        self.assertEqual(row["status"], "failed")
        self.assertEqual(row["returncode"], 7)
        self.assertEqual(row["log_sha256"], completion.sha256(Path(row["log"])))
        self.assertIn("fixture failure", Path(row["log"]).read_text())

    def test_timeout_terminates_owned_subprocess_and_keeps_evidence(self):
        code = ("import subprocess, sys, time; "
                "child=subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                "print(child.pid, flush=True); time.sleep(60)")
        row = {"name": "timeout_fixture", "command": [sys.executable, "-c", code]}
        campaign = dict(self.campaign, max_job_seconds=30.8)
        started = time.monotonic()
        with self.assertRaisesRegex(TimeoutError, "time budget"):
            completion.run_step(self.root, row, self.root, campaign, lambda: None)
        self.assertEqual(row["status"], "failed")
        self.assertIsNotNone(row["returncode"])
        self.assertNotIn("termination_error", row)
        self.assertLess(time.monotonic() - started, 15)
        self.assertTrue(Path(row["log"]).is_file())
        child_pid = int(Path(row["log"]).read_text().strip())
        self.assertFalse(runner.process_alive(child_pid))

    def test_nonzero_step_prevents_every_following_command(self):
        self.write_json("optimization/campaign.json", self.campaign)
        self.write_json("optimization/run_registry.json", {"complete": True})
        self.write_json("optimization/status.json", {"stages": {"final": {"status": "complete"}}})
        first = {"name": "first_failure", "status": "pending", "command": [sys.executable, "-c", "raise SystemExit(9)"]}
        second = {"name": "never_started", "status": "pending", "command": [sys.executable, "-c", "print('must not run')"]}
        state = {"steps": [first, second], "source_sha256": {}, "final_gate": completion.final_gate(self.root),
                 "campaign_sha256": completion.sha256(self.root / "optimization/campaign.json")}
        with self.assertRaisesRegex(RuntimeError, "exited 9"):
            completion.run_steps(self.root, state, self.root, self.campaign, lambda: None)
        self.assertEqual(first["status"], "failed")
        self.assertEqual(second["status"], "pending")
        self.assertFalse((self.root / "never_started.log").exists())

    @unittest.skipUnless(completion.os.name == "nt", "Windows taskkill output handling")
    def test_taskkill_captures_non_utf8_diagnostics_as_bytes(self):
        process = mock.Mock(pid=12345)
        process.poll.return_value = None
        result = mock.Mock(returncode=1, stderr=b"\xb4\xed\xce\xf3: fixture", stdout=b"")
        with mock.patch.object(completion.subprocess, "run", return_value=result) as run:
            with self.assertRaisesRegex(RuntimeError, "Could not stop owned process tree"):
                completion.stop_owned_tree(process)
        self.assertNotIn("text", run.call_args.kwargs)
        self.assertNotIn("encoding", run.call_args.kwargs)

    def test_archive_receipt_binds_absolute_path_size_hash_and_registry(self):
        output = self.root / "fixture.zip"
        output.write_bytes(b"synthetic receipt binding fixture; ZIP validation is the preceding CLI step")
        expected = {"archive": str(output), "bytes": output.stat().st_size,
                    "sha256": completion.sha256(output), "final_registry_sha256": "a" * 64,
                    "crc_and_sha256_verified": True}
        receipt_path = Path(str(output) + ".receipt.json")
        receipt_path.write_text(json.dumps(expected), encoding="utf-8")
        self.assertEqual(completion.verify_package_receipt(output, "a" * 64)["sha256"], expected["sha256"])
        self.assertEqual(completion.verify_package_receipt(output, "a" * 64)["receipt_sha256"], completion.sha256(receipt_path))
        for change in ({"archive": "fixture.zip"}, {"archive": str(self.root / "other.zip")},
                       {"bytes": expected["bytes"] + 1}, {"sha256": "b" * 64},
                       {"final_registry_sha256": "b" * 64}, {"crc_and_sha256_verified": False}):
            with self.subTest(change=change):
                receipt_path.write_text(json.dumps(dict(expected, **change)), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "differs from its verification receipt"):
                    completion.verify_package_receipt(output, "a" * 64)


if __name__ == "__main__":
    unittest.main()
