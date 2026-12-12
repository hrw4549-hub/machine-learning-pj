"""CPU-only synthetic replay fixtures: strict failure stays failed and immutable."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / name)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


demo, audit, runner, package, completion = [load(name) for name in
    ("create_optimization_demo.py", "verify_optimization_evidence.py", "run_optimization.py", "package_optimization.py", "complete_optimization.py")]


class OutcomeReviewTests(unittest.TestCase):
    def setUp(self):
        import cv2
        import numpy as np
        self.temp = tempfile.TemporaryDirectory(prefix="pj7_scoped_review_cpu_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        (self.root / "scripts").mkdir()
        for name in ("create_optimization_demo.py", "verify_optimization_evidence.py", "run_optimization.py"):
            shutil.copyfile(ROOT / "scripts" / name, self.root / "scripts" / name)
        self.output = self.root / "optimization/demos/deployment_holdout60_replay"
        self.source = self.root / "optimization/final/fixture"
        self.output.mkdir(parents=True)
        self.source.mkdir(parents=True)
        historical = self.root / demo.HISTORICAL_VERIFIER
        historical.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts/create_optimization_demo.py", historical)
        self.rows, self.traces = [], []
        for i in range(60):
            success = i != 59
            row = {"episode": i, "demo_id": f"demo_{i}", "status": "success" if success else "timeout",
                   "steps": 20 if success else 400, "completion_steps": 20 if success else None,
                   "first_height_success_step": 1 if success else None,
                   "max_consecutive_success_steps": 20 if success else 0,
                   "max_cube_height_above_table_m": 0.05 if success else 0.01, "table_height_m": 0.8,
                   "failure_reason": None}
            self.rows.append(row)
            for step in range(1, row["steps"] + 1):
                self.traces.append({"episode": i, "demo_id": row["demo_id"], "step": step,
                    "height_above_table_m": row["max_cube_height_above_table_m"], "reward": 0.0,
                    "height_success": success, "success_streak": step if success else 0, "action": [0.] * 7})
        protocol = {"selected_ids": [r["demo_id"] for r in self.rows], "initial_states": [f"sha{i}" for i in range(60)],
                    "env_kwargs_effective": {"camera_widths": 16, "camera_heights": 16, "camera_names": ["camera"]}}
        for directory in (self.source, self.output):
            runner.atomic_json(directory / "episodes.json", self.rows)
            runner.atomic_json(directory / "protocol.json", protocol)
            runner.atomic_json(directory / "summary.json", {"complete": True, "successes": 59})
            with (directory / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
        self.write_trace(self.source, self.traces)
        changed = copy.deepcopy(self.traces)
        changed[-1]["action"][0] = 0.5
        self.write_trace(self.output, changed)
        for i in (0, 59):
            path = self.output / f"{i:03d}_demo_{i}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (16, 16))
            self.assertTrue(writer.isOpened())
            for _ in range(self.rows[i]["steps"] + 1):
                writer.write(np.zeros((16, 16, 3), dtype=np.uint8))
            writer.release()
        for i in range(1, 59):
            shutil.copyfile(self.output / "000_demo_0.mp4", self.output / f"{i:03d}_demo_{i}.mp4")
        self.target = {"model_id": "fixture", "role": "deployment", "formal_output": self.source.relative_to(self.root).as_posix(),
            "formal_artifact_sha256": {(self.source / name).relative_to(self.root).as_posix(): runner.digest(self.source / name) for name in demo.REQUIRED},
            "output_base": self.output.relative_to(self.root).as_posix(), "checkpoint": "fixture.pt"}
        self.plan = {"selected_ids": protocol["selected_ids"], "targets": [self.target], "input_sha256": {"scripts/create_optimization_demo.py": runner.digest(historical)},
                     "deployment_model_id_selected_before_final": "fixture", "failure_case_available": True}
        runner.atomic_json(self.root / "optimization/demos/demo_plan.json", self.plan)
        self.plan_sha = runner.digest(self.root / "optimization/demos/demo_plan.json")
        self.state_path = self.root / "optimization/demos/demo_status.json"
        runner.atomic_json(self.state_path, {"demo_plan_sha256": self.plan_sha, "active_process": None,
            "jobs": {"deployment": {"status": "failed", "output": self.target["output_base"]}}})

    def write_trace(self, directory, values):
        (directory / "trajectory.jsonl").write_text("".join(json.dumps(row) + "\n" for row in values), encoding="utf-8")

    def fail_strict(self):
        with self.assertRaisesRegex(ValueError, "Replay differs"):
            demo.verify_replay(self.root, self.target, self.output, self.plan, self.plan_sha, runner, audit)
        return (self.output / "demo_verification.json").read_bytes()

    def review(self):
        context = copy.deepcopy(self.plan)
        context["input_sha256"]["scripts/create_optimization_demo.py"] = runner.digest(self.root / "scripts/create_optimization_demo.py")
        with mock.patch.object(demo.subprocess, "Popen", side_effect=AssertionError("Review must never launch GPU/process")):
            return demo.review_existing(self.root, context, runner, audit)

    def validate_package(self):
        def check(relative, expected=None):
            sha = runner.digest(package.safe_path(self.root, relative))
            if expected is not None and sha != expected:
                raise ValueError("hash mismatch")
            return sha
        return package.validate_demo_evidence(self.root, check, lambda path: demo.read(self.root / path), "fixture")

    def test_timeout_review_is_idempotent_and_preserves_strict_failure_and_status(self):
        original = self.fail_strict()
        status = self.state_path.read_bytes()
        result = self.review()
        first = (self.output / "demo_outcome_verification.json").read_bytes()
        self.assertFalse(result["strict_replay_passed"])
        self.assertEqual(result, self.review())
        self.assertEqual(first, (self.output / "demo_outcome_verification.json").read_bytes())
        self.assertEqual(original, (self.output / "demo_verification.json").read_bytes())
        self.assertEqual(status, self.state_path.read_bytes())
        receipt = demo.read(self.output / "demo_outcome_verification.json")
        self.assertEqual(receipt["successful_episodes_full_trace_equal"], 59)
        self.assertEqual(receipt["action_differences"][0]["max_absolute_action_difference"], .5)
        self.assertFalse(self.validate_package()["strict_replay_passed"])

    def test_success_action_or_non_action_difference_is_never_accepted(self):
        for mutation in ("success_action", "timeout_reward", "unknown_non_action"):
            with self.subTest(mutation=mutation):
                values = copy.deepcopy(self.traces)
                values[-1]["action"][0] = .5
                if mutation == "success_action":
                    values[0]["action"][0] = .5
                elif mutation == "timeout_reward":
                    values[-1]["reward"] = .2
                else:
                    values[-1]["extra_state"] = "different"
                self.write_trace(self.output, values)
                path = self.output / "demo_verification.json"
                if path.exists():
                    path.unlink()  # synthetic test fixture only
                self.fail_strict()
                with self.assertRaisesRegex(ValueError, "Replay differs"):
                    demo.verify_replay(self.root, self.target, self.output, self.plan, self.plan_sha, runner, audit,
                                       outcome_review=True, persist=False)

    def test_changed_source_or_original_artifact_cannot_pass_review(self):
        self.fail_strict()
        path = self.output / "trajectory.jsonl"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            self.review()
        path.write_bytes(original)
        (self.source / "summary.json").write_text('{"complete":false}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Formal source changed"):
            self.review()

    def test_unlisted_protocol_field_difference_is_rejected(self):
        protocol_path = self.output / "protocol.json"
        protocol = demo.read(protocol_path)
        protocol["hold_seconds_requested"] = 2.0
        protocol["future_protocol_extension"] = "changed"
        runner.atomic_json(protocol_path, protocol)
        # A timeout action mismatch supplies the original strict failure even though
        # the historical strict checker did not compare these extra protocol fields.
        self.fail_strict()
        with self.assertRaisesRegex(ValueError, "entire formal/replay protocol"):
            demo.verify_replay(self.root, self.target, self.output, self.plan, self.plan_sha, runner, audit,
                               outcome_review=True, persist=False)

    def test_package_rejects_scope_and_difference_proof_tampering(self):
        self.fail_strict()
        self.review()
        receipt_path = self.output / "demo_outcome_verification.json"
        top_path = self.root / "optimization/demos/demo_verification.json"
        original = demo.read(receipt_path)
        for mutation in ("scope", "success_count", "difference_count", "failed_hash"):
            with self.subTest(mutation=mutation):
                changed = copy.deepcopy(original)
                if mutation == "scope":
                    changed.pop("verification_scope")
                elif mutation == "success_count":
                    changed["successful_episodes_full_trace_equal"] = 60
                elif mutation == "difference_count":
                    changed["action_differences"][0]["differing_rows"] += 1
                else:
                    changed["strict_failure_receipt_sha256"] = "0" * 64
                runner.atomic_json(receipt_path, changed)
                top = demo.read(top_path)
                top["verification_files"][receipt_path.relative_to(self.root).as_posix()] = runner.digest(receipt_path)
                runner.atomic_json(top_path, top)
                with self.assertRaises(ValueError):
                    self.validate_package()

    def test_completion_flag_affects_only_demo_command(self):
        default = completion.planned_commands(self.root, self.root / "fixture.zip")
        opted = completion.planned_commands(self.root, self.root / "fixture.zip", True)
        for original, changed in zip(default, opted):
            if original["name"] == "demo_replay":
                self.assertEqual(changed["command"], original["command"] + ["--review-existing-replay"])
            else:
                self.assertEqual(original, changed)


if __name__ == "__main__":
    unittest.main()
