"""CPU-only integrity tests; fixtures contain no actual experiment outcomes."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package = load_script("package_optimization.py")
demo = load_script("create_optimization_demo.py")


class DemoPackageIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="pj7_demo_package_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.validated = {}
        self.identity = "baseline_train50_seed11"
        self.output = "optimization/demos/deployment_holdout60_replay"
        self.receipt_path = self.output + "/demo_verification.json"
        self.ids = [f"demo_{i}" for i in range(60)]
        self.plan = {
            "deployment_model_id_selected_before_final": self.identity,
            "selected_ids": self.ids, "input_sha256": {},
            "targets": [{"model_id": self.identity, "role": "deployment", "output_base": self.output,
                         "formal_output": "optimization/final/example", "formal_artifact_sha256": {}}],
        }
        files = {}
        for name in ("summary.json", "protocol.json", "episodes.json", "episodes.csv", "trajectory.jsonl"):
            files[self.output + "/" + name] = self.write_bytes(self.output + "/" + name, b"fixture")
        videos, episodes = [], []
        for i, identity in enumerate(self.ids):
            relative = f"{self.output}/{i:03d}_{identity}.mp4"
            # The package checks a prior decode receipt, not video contents. Video decoding
            # itself belongs to verify_optimization_evidence's separate tests.
            files[relative] = self.write_bytes(relative, b"synthetic gate fixture")
            videos.append({"path": relative, "demo_id": identity, "status": "success", "issues": []})
            episodes.append({"episode": i, "demo_id": identity, "status": "success"})
        self.receipt = {"complete": True, "passed": True, "issues": [], "model_id": self.identity,
            "role": "deployment", "formal_output": "optimization/final/example", "formal_artifact_sha256": {},
            "counts_against_official_test_denominator": False, "replay_output": self.output,
            "episodes": episodes, "video_verification": videos, "artifact_sha256": files}
        self.result = {"complete": True, "passed": True, "counts_against_official_test_denominator": False,
            "index": "optimization/demos/演示索引.md", "recorded_models": 1, "recorded_episodes": 60}
        self.result["index_sha256"] = self.write_bytes(self.result["index"], "完整演示\n".encode())
        self.refresh()

    def write_bytes(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def write_json(self, relative, value):
        return self.write_bytes(relative, package.json_bytes(value))

    def refresh(self):
        self.result["demo_plan_sha256"] = self.write_json("optimization/demos/demo_plan.json", self.plan)
        self.receipt["demo_plan_sha256"] = self.result["demo_plan_sha256"]
        self.result["verification_files"] = {self.receipt_path: self.write_json(self.receipt_path, self.receipt)}
        self.write_json("optimization/demos/demo_verification.json", self.result)

    def check(self, relative, expected=None):
        actual = package.digest(package.safe_path(self.root, relative))
        if expected is not None and actual != expected:
            raise ValueError("SHA256 mismatch")
        if relative in self.validated and self.validated[relative] != actual:
            raise ValueError("Changed during validation")
        self.validated[relative] = actual
        return actual

    def load_json(self, relative):
        data = package.safe_path(self.root, relative).read_bytes()
        self.check(relative, hashlib.sha256(data).hexdigest())
        return json.loads(data)

    def validate(self):
        self.validated.clear()
        return package.validate_demo_evidence(self.root, self.check, self.load_json, self.identity)

    def test_complete_receipt_covers_every_packaged_artifact(self):
        result = self.validate()
        self.assertEqual(result["videos"], 60)
        self.assertTrue(set(self.receipt["artifact_sha256"]).issubset(self.validated))
        self.assertIn(self.receipt_path, self.validated)
        self.assertIn(self.result["index"], self.validated)

    def test_missing_or_extra_video_hash_is_rejected(self):
        original = copy.deepcopy(self.receipt["artifact_sha256"])
        for mutation in ("missing", "extra"):
            with self.subTest(mutation=mutation):
                self.receipt["artifact_sha256"] = dict(original)
                if mutation == "missing":
                    self.receipt["artifact_sha256"].pop(self.receipt["video_verification"][0]["path"])
                else:
                    self.receipt["artifact_sha256"]["unrelated.mp4"] = "0" * 64
                self.refresh()
                with self.assertRaisesRegex(ValueError, "inventory"):
                    self.validate()

    def test_wrong_receipt_index_and_video_paths_are_rejected(self):
        original_receipt, original_result = copy.deepcopy(self.receipt), copy.deepcopy(self.result)
        for mutation in ("receipt", "index", "video"):
            with self.subTest(mutation=mutation):
                self.receipt, self.result = copy.deepcopy(original_receipt), copy.deepcopy(original_result)
                self.receipt_path = self.output + "/demo_verification.json"
                if mutation == "receipt":
                    self.receipt_path = "optimization/demos/elsewhere.json"
                elif mutation == "index":
                    self.result["index"] = "optimization/demos/other.md"
                    self.result["index_sha256"] = self.write_bytes(self.result["index"], b"other")
                else:
                    self.receipt["video_verification"][1]["path"] = self.receipt["video_verification"][0]["path"]
                self.refresh()
                with self.assertRaises(ValueError):
                    self.validate()

    def test_changed_video_is_rejected_despite_passed_receipt(self):
        self.write_bytes(self.receipt["video_verification"][0]["path"], b"altered")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.validate()

    def test_reordered_episodes_and_changed_deployment_are_rejected(self):
        self.receipt["episodes"][0], self.receipt["episodes"][1] = self.receipt["episodes"][1], self.receipt["episodes"][0]
        self.refresh()
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.validate()
        self.plan["deployment_model_id_selected_before_final"] = "posthoc_favorite"
        self.refresh()
        with self.assertRaisesRegex(ValueError, "preselected"):
            self.validate()

    def test_no_plan_leaves_original_package_behavior(self):
        (self.root / "optimization/demos/demo_plan.json").unlink()
        with mock.patch.object(package, "read_json", side_effect=AssertionError("Unexpected outcome read")):
            self.assertIsNone(self.validate())

    def test_incomplete_campaign_gates_do_not_open_outcomes(self):
        for registry_complete in (False, True):
            with self.subTest(registry_complete=registry_complete):
                self.write_json("optimization/run_registry.json", {"complete": registry_complete})
                self.write_json("optimization/status.json", {"stages": {"final": {"status": "running"}}})
                allowed = {"run_registry.json", "status.json"}
                def guarded_read(path):
                    self.assertIn(Path(path).name, allowed)
                    return json.loads(Path(path).read_bytes())
                with mock.patch.object(package, "read_json", side_effect=guarded_read):
                    self.assertTrue(package.gate(self.root)[2])
                with mock.patch.object(demo, "read", side_effect=guarded_read):
                    self.assertTrue(demo.completion_gate(self.root)[2])

    def test_fingerprinted_json_binds_bom_and_exact_bytes(self):
        path = self.root / "receipt.json"
        data = b'\xef\xbb\xbf{"passed": true}\r\n'
        path.write_bytes(data)
        value, sha = demo.read_fingerprinted(path)
        self.assertEqual(value, {"passed": True})
        self.assertEqual(sha, hashlib.sha256(data).hexdigest())

    def test_cached_replay_rejects_a_receipt_read_that_differs_from_trusted_hash(self):
        path = self.root / self.receipt_path
        trusted = package.digest(path)
        altered = copy.deepcopy(self.receipt)
        altered["episodes"][0]["status"] = "timeout"
        altered_bytes = package.json_bytes(altered)
        read_bytes = Path.read_bytes
        def changing_read(candidate):
            return altered_bytes if candidate == path else read_bytes(candidate)
        # Model a receipt changing during read and reverting before the separate digest.
        # The cached fast path must validate the exact bytes it parsed.
        with mock.patch.object(Path, "read_bytes", changing_read):
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                demo.verify_replay(self.root, self.plan["targets"][0], self.root / self.output,
                    self.plan, self.result["demo_plan_sha256"], SimpleNamespace(digest=package.digest),
                    SimpleNamespace(safe_path=package.safe_path), trusted_receipt_sha=trusted)

    def test_archive_rejects_changed_validated_or_streamed_bytes(self):
        relative = "optimization/demos/演示索引.md"
        path = self.root / relative
        original = b"original"
        for when in ("before", "during"):
            with self.subTest(when=when):
                path.write_bytes(original)
                expected = package.digest(path)
                included = [{"path": relative, "bytes": len(original)}]
                evidence = {"validated_sha256": {relative: expected}}
                if when == "before":
                    path.write_bytes(b"modified")
                digest = package.digest
                def changing_digest(candidate):
                    actual = digest(candidate)
                    if when == "during" and Path(candidate) == path:
                        path.write_bytes(b"modified")
                    return actual
                with mock.patch.object(package, "generated_files", return_value={}), \
                        mock.patch.object(package, "digest", side_effect=changing_digest):
                    with self.assertRaisesRegex(ValueError, "changed"):
                        package.package(self.root, self.root / f"{when}.zip", False, included, [], evidence)
                self.assertFalse((self.root / f"{when}.zip").exists())


if __name__ == "__main__":
    unittest.main()
