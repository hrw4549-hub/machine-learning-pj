"""Serial, resumable Lift optimization campaign with immutable completed records.

Run with the project Python: scripts/run_optimization.py --stage screen
No job runs in parallel. A campaign deadline persists across process restarts.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ["baseline", "low_lr", "shift4", "chunk10", "kl1"]
MILESTONES = [200, 600, 2000, 6000, 10000]
SEEDS = [11, 22, 33, 44, 55]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def freeze_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f"Refusing to change frozen record: {path}")
    else:
        # The campaign OS lock serializes writers. Publish only a complete fsynced file.
        atomic_json(path, value)


def utc(epoch=None):
    return datetime.fromtimestamp(time.time() if epoch is None else epoch, timezone.utc).isoformat()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def process_alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_uint, ctypes.c_bool, ctypes.c_uint]
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == 5  # Access denied is conservatively alive.
        try:
            code = ctypes.c_uint()
            kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259
        finally:
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def runtime_identity(python):
    """Read versions without importing torch or creating a GPU context."""
    code = r'''
import hashlib, importlib.metadata as md, json, pathlib, sys
names = ['torch','torchvision','numpy','h5py','einops','ipython','PyYAML','matplotlib',
         'mujoco','robosuite','mink','numba','opencv-python','scipy','pillow','packaging']
versions = {}
for name in names:
    try: versions[name] = md.version(name)
    except md.PackageNotFoundError: versions[name] = None
files = {}
try:
    dist = md.distribution('robosuite')
    for relative in ['robosuite/utils/binding_utils.py','robosuite/utils/mujoco.dll']:
        path = pathlib.Path(dist.locate_file(relative))
        if path.is_file(): files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
except md.PackageNotFoundError:
    pass
print(json.dumps({'python':sys.version,'executable':sys.executable,
    'executable_sha256':hashlib.sha256(pathlib.Path(sys.executable).read_bytes()).hexdigest(),
    'package_versions':versions,'robosuite_runtime_patch_sha256':files},sort_keys=True))
'''
    result = subprocess.run([python, "-c", code], check=True, capture_output=True, text=True, encoding="utf-8", timeout=30)
    return json.loads(result.stdout)


@contextmanager
def campaign_lock(path):
    """OS advisory lock is automatically released even after a process crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def prevent_system_sleep():
    """Request wakefulness only for this runner thread, without changing settings."""
    previous = None
    if os.name == "nt":
        import ctypes
        setter = ctypes.windll.kernel32.SetThreadExecutionState
        setter.argtypes = [ctypes.c_uint]
        setter.restype = ctypes.c_uint
        previous = setter(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        if not previous:
            raise OSError("Could not request process-local prevention of system sleep")
    try:
        yield
    finally:
        if previous is not None:
            setter(previous)


class Campaign:
    def __init__(self, root, python, dry_run=False):
        self.root = Path(root).resolve()
        self.directory = self.root / "optimization"
        self.python = str(Path(python).resolve())
        self.dry_run = dry_run
        self._hash_cache = {}
        execution_sources = {path: self.sha(path) for path in self.source_inputs("evaluation")}
        runtime = runtime_identity(self.python)
        split_manifest_path = "optimization/data/splits/manifest.json"
        split_manifest = read_json(self.path(split_manifest_path))
        for field, hash_field in [("source_raw", "source_raw_sha256"), ("source_images", "source_images_sha256")]:
            if self.sha(split_manifest[field]) != split_manifest[hash_field]:
                raise RuntimeError(f"Frozen split source changed: {field}")
        for name, ids in split_manifest["splits"].items():
            path = self.directory / "data/splits" / f"{name}.txt"
            if path.exists() and path.read_text(encoding="utf-8-sig").split() != ids:
                raise RuntimeError(f"Split text differs from frozen manifest: {name}")
        frozen_paths = [split_manifest_path, split_manifest["source_raw"], split_manifest["source_images"],
                        "optimization/random_dev/manifest.json", "optimization/random_holdout/manifest.json"]
        frozen_paths += [self.relative(path) for path in sorted((self.directory / "data/splits").glob("*.txt"))]
        frozen_data = {path: self.sha(path) for path in frozen_paths}
        plan_path = self.directory / "campaign.json"
        if not plan_path.exists():
            configs = {name: f"optimization/configs/{name}.json" for name in RECIPES}
            for path in configs.values():
                config = read_json(self.root / path)
                if config["steps"] != 10000 or config["checkpoint_steps"] != MILESTONES:
                    raise ValueError(f"Unexpected screening budget: {path}")
            # Include preparation and externally launched baseline in the 72 hours.
            preparation_plan = self.root / "OPTIMIZATION_PLAN.md"
            if not preparation_plan.is_file():
                raise FileNotFoundError("OPTIMIZATION_PLAN.md is required to anchor the campaign deadline")
            started = min(time.time(), preparation_plan.stat().st_ctime)
            plan = {
                "schema_version": 1, "created_at": utc(), "started_epoch": started,
                "deadline_epoch": started + 72 * 3600, "max_job_seconds": 12 * 3600,
                "minimum_free_bytes": 3 * 1024**3, "screen_seed": 42,
                "replicate_seeds": SEEDS, "milestones": MILESTONES,
                "configs": configs,
                "config_sha256": {name: digest(self.root / path) for name, path in configs.items()},
                "candidates": [{"name": name, "recipe": name, "policy_flags": []} for name in RECIPES]
                    + [{"name": "baseline_temporal", "recipe": "baseline", "policy_flags": ["--temporal-ensemble"]}],
                "valid_dataset": "inputs/lift_data/data/processed/lift_ph_image128_90demos.hdf5",
                "valid_split": "inputs/lift_data/splits/valid.txt",
                "random_dev": "optimization/random_dev/manifest.json",
                "random_holdout": "optimization/random_holdout/manifest.json",
                "replicate_dataset": "optimization/data/lift_image128_train100.hdf5",
                "replicate_split_dir": "optimization/data/splits",
                "final_dataset": "inputs/lift_data/data/raw/low_dim_v15.hdf5",
                "final_split": "optimization/data/splits/test.txt",
                "checkpoint_selection": ["maximum_valid_successes", "minimum_mean_success_steps", "earliest_step"],
                "candidate_selection": ["maximum_min_valid_dev_success_rate", "maximum_sum_valid_dev_success_rate",
                                        "minimum_mean_of_valid_dev_success_step_means", "lexicographic_name"],
                "success_protocol": {"height_margin_m": 0.04, "hold_seconds": 1.0, "horizon": 400,
                                     "execution_horizon": 1, "temporal_coefficient": 0.01},
                "screening_never_reads_final_outcomes": True,
                "execution_source_sha256": execution_sources,
                "runtime_identity": runtime,
                "frozen_data_sha256": frozen_data,
            }
            if not dry_run:
                freeze_json(plan_path, plan)
            self.plan = plan
        else:
            self.plan = read_json(plan_path)
        if self.plan.get("schema_version") != 1:
            raise ValueError("Unsupported campaign schema")
        if self.plan.get("execution_source_sha256") != execution_sources:
            raise RuntimeError("Executable source/dependency pins changed after the campaign was frozen")
        if self.plan.get("runtime_identity") != runtime:
            raise RuntimeError("Python/package runtime changed after the campaign was frozen")
        if self.plan.get("frozen_data_sha256") != frozen_data:
            raise RuntimeError("Data sources, split IDs or generated-state manifests changed after campaign freeze")
        if self.plan["max_job_seconds"] > 12 * 3600 or self.plan["deadline_epoch"] - self.plan["started_epoch"] > 72 * 3600 + 1:
            raise ValueError("Campaign exceeds authorized time limits")
        for name, path in self.plan["configs"].items():
            if self.sha(path) != self.plan["config_sha256"][name]:
                raise ValueError(f"Frozen config changed: {path}")
        self.status_path = self.directory / "status.json"
        self.status = read_json(self.status_path) if self.status_path.exists() else {
            "schema_version": 1, "campaign_sha256": digest(plan_path) if plan_path.exists() else None,
            "started_at": utc(self.plan["started_epoch"]), "deadline": utc(self.plan["deadline_epoch"]),
            "jobs": {}, "stages": {}, "active_job": None,
        }
        if plan_path.exists() and self.status["campaign_sha256"] != digest(plan_path):
            raise ValueError("Campaign plan hash differs from status")
        self.retention_path = self.directory / "retention.json"
        self.retention = read_json(self.retention_path) if self.retention_path.exists() else {"schema_version": 1, "entries": []}
        active = self.status.get("active_job")
        if active and not dry_run:
            active_record = self.status["jobs"].get(active, {})
            attempts = active_record.get("attempts", [])
            if attempts and process_alive(attempts[-1].get("pid")):
                raise RuntimeError(f"Previous child process is still running for {active}; refusing parallel GPU work")

    def path(self, path):
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.root / candidate

    def relative(self, path):
        return str(self.path(path).resolve().relative_to(self.root)).replace("\\", "/")

    def sha(self, path):
        absolute = self.path(path)
        stat = absolute.stat()
        key = (str(absolute), stat.st_size, stat.st_mtime_ns)
        if key not in self._hash_cache:
            self._hash_cache[key] = digest(absolute)
        return self._hash_cache[key]

    def save(self):
        if not self.dry_run:
            self.status["updated_at"] = utc()
            atomic_json(self.status_path, self.status)

    def check_limits(self):
        remaining = self.plan["deadline_epoch"] - time.time()
        if remaining <= 30:
            raise TimeoutError("Stopping within the final 30 seconds of the persistent 72-hour budget")
        free = shutil.disk_usage(self.root).free
        if free < self.plan["minimum_free_bytes"]:
            raise OSError(f"Free disk space below 3 GiB ({free} bytes); no data was deleted")
        return remaining

    def source_inputs(self, kind):
        paths = sorted(self.root.glob("src/*.py"))
        paths += sorted((self.root / "vendor/act").rglob("*.py"))
        paths += [path for path in (self.root / "requirements-train.txt", self.root / "requirements-eval.txt") if path.exists()]
        if (self.root / "scripts/run_optimization.py").exists():
            paths.append(self.root / "scripts/run_optimization.py")
        if kind == "evaluation":
            paths += [path for path in (self.root / "scripts/evaluate.py", self.root / "scripts/evaluate_randomized.py") if path.exists()]
        return [self.relative(path) for path in paths]

    def verify_completed(self, record):
        for path, wanted in record["artifact_sha256"].items():
            if not self.path(path).is_file() and self.authorized_removal(path, wanted, record):
                continue
            if not self.path(path).is_file() or self.sha(path) != wanted:
                raise RuntimeError(f"Completed artifact is missing or modified: {path}")
        return self.path(record["output"])

    def authorized_removal(self, path, wanted, record):
        """Only a saved selection-backed receipt can excuse a missing milestone."""
        for entry in self.retention["entries"]:
            if entry["path"] != path or entry["sha256"] != wanted or entry["training_output"] != record["output"]:
                continue
            if entry["campaign_sha256"] != self.status["campaign_sha256"]:
                raise RuntimeError("Retention receipt belongs to a different campaign")
            if self.path(path).resolve().parent != self.path(record["output"]).resolve() or not re.fullmatch(r"step_\d{6}\.pt", Path(path).name):
                raise RuntimeError("Invalid retention target")
            for selection_path, selection_hash in entry["selection_sha256"].items():
                if self.sha(selection_path) != selection_hash:
                    raise RuntimeError("Retention selection evidence changed")
                if read_json(self.path(selection_path))["chosen"]["checkpoint"] == path:
                    raise RuntimeError("Retention receipt attempted to delete a selected checkpoint")
            return True
        return False

    def retain_selected(self, training_output, selection_prefixes):
        """Delete only this campaign's verified, unselected milestone weights.

        The append-only receipt is atomically saved before unlink, so interruption
        between those operations can be resumed without rewriting trial records.
        """
        training_output = self.path(training_output).resolve()
        allowed_parents = {(self.directory / name).resolve() for name in ("screen", "replicate")}
        if training_output.parent not in allowed_parents:
            raise ValueError("Retention is restricted to exact screen/replicate training directories")
        relative_output = self.relative(training_output)
        matches = [(key, record) for key, record in self.status["jobs"].items()
                   if record.get("output") == relative_output and record["specification"]["kind"] == "training"]
        if len(matches) != 1 or matches[0][1].get("status") != "complete":
            raise RuntimeError("Retention requires one verified completed training record")
        job_id, record = matches[0]
        selected, evidence, advertised = set(), {}, {}
        for prefix in selection_prefixes:
            path = self.directory / "selections" / f"{prefix}.json"
            selection = read_json(path)
            evidence[self.relative(path)] = self.sha(path)
            selected.add(selection["chosen"]["checkpoint"])
            for row in selection["milestones"]:
                advertised[row["checkpoint"]] = row["checkpoint_sha256"]
        if not selected:
            raise RuntimeError("Refusing retention without a selected checkpoint")
        for step in self.plan["milestones"]:
            path = training_output / f"step_{step:06d}.pt"
            relative = self.relative(path)
            if relative in selected:
                if self.sha(path) != advertised[relative]:
                    raise RuntimeError("Selected checkpoint changed before retention")
                continue
            wanted = record["artifact_sha256"].get(relative)
            if not wanted or advertised.get(relative) != wanted:
                raise RuntimeError("Unselected checkpoint lacks matching training/selection SHA evidence")
            if not path.exists():
                if not self.authorized_removal(relative, wanted, record):
                    raise FileNotFoundError(path)
                continue
            if path.resolve().parent != training_output or self.sha(path) != wanted:
                raise RuntimeError("Retention target path or SHA mismatch")
            if not self.authorized_removal(relative, wanted, record):
                self.retention["entries"].append({
                    "authorized_at": utc(), "campaign_sha256": self.status["campaign_sha256"],
                    "job_id": job_id, "training_output": relative_output, "path": relative,
                    "sha256": wanted, "bytes": path.stat().st_size, "selection_sha256": evidence,
                    "reason": "All related policies completed fixed validation selection; milestone not selected. Keep best.pt, last.pt and all selected steps.",
                })
                atomic_json(self.retention_path, self.retention)
                self.status["retention_sha256"] = self.sha(self.retention_path)
                self.save()
            path.unlink()
            print(json.dumps({"retained_selection_removed_unselected": relative, "sha256": wanted}), flush=True)

    def validate_output(self, output, kind, expected):
        summary = read_json(output / "summary.json")
        if kind == "training":
            if summary.get("steps") != expected["steps"] or not summary.get("status", "").startswith("training_complete"):
                raise ValueError("Training did not reach the frozen update budget")
            actual = read_json(output / "config.json")
            if actual != expected["config"]:
                raise ValueError("Completed training configuration differs from the requested configuration")
            artifacts = [output / name for name in [
                "summary.json", "config.json", "stats.json", "metrics.csv", "best.pt", "last.pt",
                "runtime.json", "splits.json", "env_args.json", "pip_freeze.txt",
            ]]
            artifacts += [output / f"step_{step:06d}.pt" for step in self.plan["milestones"]]
        else:
            n = expected["episodes"]
            if (summary.get("complete") is not True or summary.get("planned_episodes") != n
                    or summary.get("executed_episodes") != n or summary.get("error_episodes", 0)):
                raise ValueError("Evaluation is incomplete or has the wrong episode count")
            success = summary["successes"]
            if not 0 <= success <= n or not math.isclose(summary["success_rate"], success / n):
                raise ValueError("Invalid evaluation success counts")
            mean = summary.get("completion_steps_mean_success_only")
            if success and (mean is None or not math.isfinite(mean) or mean <= 0):
                raise ValueError("Invalid completion steps for successful episodes")
            protocol = read_json(output / "protocol.json")
            for key, value in expected["protocol"].items():
                if protocol.get(key) != value:
                    raise ValueError(f"Evaluation protocol mismatch: {key}")
            criterion = protocol.get("success_protocol", protocol)
            for key, value in {"height_margin_m": 0.04, "hold_steps": 20, "control_freq_hz": 20, "horizon": 400}.items():
                if criterion.get(key) != value:
                    raise ValueError(f"Evaluation success criterion mismatch: {key}")
            episodes = read_json(output / "episodes.json")
            if len(episodes) != n or [row[expected["id_key"]] for row in episodes] != expected["protocol"]["selected_ids"]:
                raise ValueError("Evaluation rows do not match frozen initial-state order")
            for state, field in [("success", "successes"), ("timeout", "timeouts"), ("failure", "failures")]:
                if sum(row["status"] == state for row in episodes) != summary[field]:
                    raise ValueError(f"Episode rows disagree with {field}")
            if any(row["status"] not in {"success", "timeout", "failure"} for row in episodes):
                raise ValueError("Completed evaluation contains an unclassified/error episode")
            steps = [row["completion_steps"] for row in episodes if row["status"] == "success"]
            if (any(not isinstance(step, int) or isinstance(step, bool) or not 20 <= step <= 400 for step in steps)
                    or summary.get("completion_steps_values_success_only") != steps):
                raise ValueError("Successful completion steps disagree between summary and episode rows")
            if steps and not math.isclose(float(mean), statistics.mean(steps), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("Successful completion mean disagrees with episode rows")
            if not steps and mean is not None:
                raise ValueError("Zero-success evaluation must have a null completion mean")
            artifacts = [output / name for name in ["summary.json", "protocol.json", "episodes.json", "episodes.csv"]]
            if (output / "trajectory.jsonl").exists():
                artifacts.append(output / "trajectory.jsonl")
        for artifact in artifacts:
            if not artifact.is_file():
                raise FileNotFoundError(artifact)
        return summary, artifacts

    def job(self, job_id, command, output, kind, expected, inputs, adopt=False):
        """Run one subprocess; command contains a literal {output} placeholder."""
        output = self.path(output)
        if self.directory.resolve() not in output.resolve().parents:
            raise ValueError("Campaign outputs must remain under optimization/")
        input_hashes = {self.relative(path): self.sha(path) for path in inputs + self.source_inputs(kind)}
        specification = {"command": command, "kind": kind, "expected": expected, "input_sha256": input_hashes}
        old = self.status["jobs"].get(job_id)
        if old and old["specification"] != specification:
            raise RuntimeError(f"Job inputs changed; use a separately frozen campaign: {job_id}")
        if old and old.get("status") == "complete":
            return self.verify_completed(old)
        if self.dry_run:
            print(json.dumps({"dry_run": job_id, "command": command, "output": self.relative(output)}), flush=True)
            return output
        self.check_limits()
        record = old or {"specification": specification, "attempts": [], "output": self.relative(output)}
        self.status["jobs"][job_id] = record
        precompleted = False
        if adopt and output.exists() and (output / "summary.json").exists():
            try:
                existing_summary = read_json(output / "summary.json")
            except (json.JSONDecodeError, UnicodeDecodeError):
                # Training resumes last.pt and preserves/rebuilds a damaged final summary.
                existing_summary = {}
            precompleted = (existing_summary.get("steps") == expected["steps"]
                            and existing_summary.get("status", "").startswith("training_complete"))
        if precompleted:
            summary, artifacts = self.validate_output(output, kind, expected)
            record.update(status="complete", adopted_precompleted=True, completed_at=utc(), summary=summary,
                          artifact_sha256={self.relative(path): self.sha(path) for path in artifacts})
            record["adoption_provenance"] = {
                "source_hashes_are_adoption_time_checks_not_original_launch_evidence": True,
                "runtime_identity_is_current_campaign_runtime_not_external_launch_runtime": True,
                "note": ("Externally launched screening baseline began before resume validation/finalization "
                         "and metadata atomic-write reliability fixes. Root reports these fixes leave "
                         "fresh-training forward/RNG/optimizer behavior unchanged. "
                         "Current source/runtime identity must not be presented as its original launch identity; "
                         "external runtime.json and clean_environment_verification.json document the environments."
                         if self.relative(output) == "optimization/screen/baseline"
                         else "Precompleted output validated against current requested config; original launcher was not this runner.")}
            self.save()
            print(json.dumps({"adopted_complete": job_id, "output": record["output"]}), flush=True)
            return output
        attempt_number = len(record["attempts"]) + 1
        if kind == "evaluation" and output.exists():
            output = output.with_name(output.name + f"_attempt{attempt_number:03d}")
            if output.exists():
                raise FileExistsError(f"Refusing to overwrite an existing evaluation attempt: {output}")
        args = [str(output) if item == "{output}" else str(item) for item in command]
        if kind == "training" and output.exists() and any(output.iterdir()):
            last = output / "last.pt"
            if not last.exists():
                raise RuntimeError(f"Partial training has no recoverable last.pt: {output}")
            args += ["--resume", str(last)]
        log = self.directory / "logs" / f"{job_id}_attempt{attempt_number:03d}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        attempt = {"number": attempt_number, "started_at": utc(), "command": args,
                   "log": self.relative(log), "output": self.relative(output)}
        record["attempts"].append(attempt)
        record.update(status="running", output=self.relative(output))
        self.status["active_job"] = job_id
        self.save()
        print(json.dumps({"starting": job_id, "attempt": attempt_number, "log": self.relative(log)}), flush=True)
        started = time.monotonic()
        process = None
        try:
            environment = os.environ.copy()
            environment["PYTHONUNBUFFERED"] = "1"
            environment["PYTHONIOENCODING"] = "utf-8"
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            with log.open("x", encoding="utf-8") as stream:
                process = subprocess.Popen([self.python] + args, cwd=self.root, env=environment,
                                           stdout=stream, stderr=subprocess.STDOUT, creationflags=flags)
                attempt["pid"] = process.pid
                self.save()
                while process.poll() is None:
                    self.check_limits()
                    if time.monotonic() - started >= self.plan["max_job_seconds"] - 30:
                        raise TimeoutError("Stopping 30 seconds before the 12-hour single-job limit")
                    time.sleep(2)
                attempt["exit_code"] = process.returncode
            if process.returncode:
                raise RuntimeError(f"Job exited {process.returncode}; inspect {log}")
            summary, artifacts = self.validate_output(output, kind, expected)
            artifacts.append(log)
            record.update(status="complete", completed_at=utc(), summary=summary,
                          artifact_sha256={self.relative(path): self.sha(path) for path in artifacts})
            print(json.dumps({"completed": job_id, "elapsed_seconds": time.monotonic() - started}), flush=True)
            return output
        except BaseException as exc:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            record.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=repr(exc))
            attempt["error"] = repr(exc)
            raise
        finally:
            attempt["finished_at"] = utc()
            attempt["elapsed_seconds"] = time.monotonic() - started
            self.status["active_job"] = None
            self.save()

    def train(self, recipe, split, seed, output, config_path=None, adopt=False):
        config_path = config_path or self.plan["configs"][recipe]
        config = read_json(self.path(config_path))
        expected_config = dict(config, seed=seed, train_split=split)
        inputs = [config_path, config["dataset"]]
        inputs += [str(Path(config["split_dir"]) / (name + ".txt")) for name in (split, "valid", "test")]
        return self.job(f"train_{recipe}_{split}_seed{seed}",
                        ["-m", "src.train", "--config", str(self.path(config_path)), "--split", split,
                         "--seed", str(seed), "--max-hours", "11.9", "--output", "{output}"],
                        output, "training", {"steps": config["steps"], "config": expected_config}, inputs, adopt=adopt)

    def evaluate(self, job_id, checkpoint, output, policy_flags, mode="valid"):
        inputs = [checkpoint]
        expected_protocol = {"checkpoint_sha256": self.sha(checkpoint), "execution_horizon": 1,
                             "temporal_ensemble": "--temporal-ensemble" in policy_flags, "temporal_coeff": 0.01}
        common = ["--checkpoint", str(self.path(checkpoint)), "--output", "{output}",
                  "--horizon", "400", "--execution-horizon", "1"] + policy_flags
        if mode in ("valid", "holdout"):
            dataset = self.plan["valid_dataset" if mode == "valid" else "final_dataset"]
            split = self.plan["valid_split" if mode == "valid" else "final_split"]
            ids = [s.strip() for s in self.path(split).read_text(encoding="utf-8-sig").splitlines() if s.strip()]
            count = len(ids)
            expected_count = 20 if mode == "valid" else 60
            if count != expected_count:
                raise ValueError(f"{mode} must contain exactly {expected_count} frozen episode IDs")
            command = ["scripts/evaluate.py", "--dataset", str(self.path(dataset)), "--split-file", str(self.path(split))] + common
            inputs += [dataset, split]
            expected_protocol.update(dataset_sha256=self.sha(dataset), split_sha256=self.sha(split), selected_ids=ids)
            id_key = "demo_id"
        else:
            manifest_path = self.plan["random_dev" if mode == "dev" else "random_holdout"]
            manifest = read_json(self.path(manifest_path))
            count = 20 if mode == "dev" else 200
            purpose = "development" if mode == "dev" else "sealed_holdout"
            if not manifest.get("complete") or manifest["count"] != count or manifest["purpose"] != purpose:
                raise ValueError(f"Unexpected random manifest for {mode}")
            for key, value in {"height_margin_m": 0.04, "hold_steps": 20, "control_freq_hz": 20, "horizon": 400}.items():
                if manifest["success_protocol"].get(key) != value:
                    raise ValueError(f"Random manifest criterion differs: {key}")
            command = ["scripts/evaluate_randomized.py", "--initial-states-file", str(self.path(manifest_path))] + common
            inputs.append(manifest_path)
            expected_protocol.update(manifest_sha256=self.sha(manifest_path), selected_ids=[e["id"] for e in manifest["episodes"]], purpose=purpose)
            id_key = "initial_state_id"
        return self.job(job_id, command, output, "evaluation", {"episodes": count,
                        "protocol": expected_protocol, "id_key": id_key}, inputs)

    @staticmethod
    def completion_mean(summary):
        value = summary.get("completion_steps_mean_success_only")
        return float(value) if summary.get("successes") and value is not None else float("inf")

    def select_checkpoint(self, candidate, training_output, prefix):
        selection_path = self.directory / "selections" / f"{prefix}.json"
        if selection_path.exists():
            frozen = read_json(selection_path)
            if any(frozen[key] != candidate[source] for key, source in
                   [("candidate", "name"), ("recipe", "recipe"), ("policy_flags", "policy_flags")]):
                raise RuntimeError("Frozen checkpoint selection belongs to a different policy")
            if [row["step"] for row in frozen["milestones"]] != self.plan["milestones"]:
                raise RuntimeError("Frozen checkpoint selection has different milestones")
            for row in frozen["milestones"]:
                if self.sha(self.path(row["valid_output"]) / "summary.json") != row["valid_summary_sha256"]:
                    raise RuntimeError("Frozen validation summary changed")
                record = self.status["jobs"][f"{prefix}_valid_step{row['step']:06d}"]
                if record.get("status") != "complete":
                    raise RuntimeError("Checkpoint selection references an incomplete validation job")
                self.verify_completed(record)
            chosen = frozen["chosen"]
            if self.path(chosen["checkpoint"]).resolve().parent != self.path(training_output).resolve():
                raise RuntimeError("Selected checkpoint is outside this training group")
            if self.sha(chosen["checkpoint"]) != chosen["checkpoint_sha256"]:
                raise RuntimeError("Frozen chosen checkpoint changed")
            return frozen
        rows = []
        for step in self.plan["milestones"]:
            checkpoint = training_output / f"step_{step:06d}.pt"
            output = self.evaluate(f"{prefix}_valid_step{step:06d}", checkpoint,
                                   training_output / f"eval_{candidate['name']}_valid_step{step:06d}",
                                   candidate["policy_flags"])
            summary = read_json(output / "summary.json")
            rows.append({"step": step, "checkpoint": self.relative(checkpoint), "checkpoint_sha256": self.sha(checkpoint),
                         "valid_output": self.relative(output), "valid_summary": summary,
                         "valid_summary_sha256": self.sha(output / "summary.json")})
        chosen = min(rows, key=lambda row: (-row["valid_summary"]["successes"],
                                           self.completion_mean(row["valid_summary"]), row["step"]))
        selected = {"candidate": candidate["name"], "recipe": candidate["recipe"],
                    "policy_flags": candidate["policy_flags"], "chosen": chosen, "milestones": rows}
        freeze_json(selection_path, selected)
        return selected

    def screen(self):
        outputs = {recipe: self.train(recipe, "train_50", self.plan["screen_seed"],
                    self.directory / "screen" / recipe, adopt=True) for recipe in RECIPES}
        candidates = []
        for candidate in self.plan["candidates"]:
            prefix = "screen_" + candidate["name"]
            selected = self.select_checkpoint(candidate, outputs[candidate["recipe"]], prefix)
            dev_output = self.evaluate(prefix + "_random_dev", selected["chosen"]["checkpoint"],
                                       self.directory / "screen" / candidate["name"] / "random_dev",
                                       candidate["policy_flags"], mode="dev")
            selected = dict(selected, dev_output=self.relative(dev_output), dev_summary=read_json(dev_output / "summary.json"),
                            dev_summary_sha256=self.sha(dev_output / "summary.json"))
            candidates.append(selected)

        def rank(row):
            valid, dev = row["chosen"]["valid_summary"], row["dev_summary"]
            return (-min(valid["success_rate"], dev["success_rate"]),
                    -(valid["success_rate"] + dev["success_rate"]),
                    (self.completion_mean(valid) + self.completion_mean(dev)) / 2, row["candidate"])

        ranked = sorted(candidates, key=rank)
        selection = {"schema_version": 1, "campaign_sha256": digest(self.directory / "campaign.json"),
                     "ranking_rule": self.plan["candidate_selection"], "winner": ranked[0], "ranking": ranked,
                     "chosen_config": self.plan["configs"][ranked[0]["recipe"]],
                     "policy_flags": ranked[0]["policy_flags"], "final_data_used": False}
        freeze_json(self.directory / "selection.json", selection)
        for recipe, output in outputs.items():
            prefixes = ["screen_" + item["name"] for item in self.plan["candidates"] if item["recipe"] == recipe]
            self.retain_selected(output, prefixes)
        self.status["stages"]["screen"] = {"status": "complete", "selection_sha256": self.sha(self.directory / "selection.json")}
        self.save()
        print(json.dumps({"screen_winner": ranked[0]["candidate"], "selection": "optimization/selection.json"}), flush=True)

    def stage_record(self, stage, filename, hash_key):
        state = self.status["stages"].get(stage, {})
        if state.get("status") != "complete":
            raise RuntimeError(f"Complete {stage} before this stage")
        path = self.directory / filename
        if self.sha(path) != state[hash_key]:
            raise RuntimeError(f"Frozen {stage} selection has changed")
        return read_json(path)

    def replicate(self):
        selection = self.stage_record("screen", "selection.json", "selection_sha256")
        winner = selection["winner"]
        winner_candidate = {"name": winner["candidate"], "recipe": winner["recipe"],
                            "policy_flags": winner["policy_flags"]}
        baseline = {"name": "baseline", "recipe": "baseline", "policy_flags": []}
        # De-duplicate identical methods: temporal and ordinary baseline share training,
        # but each keeps its own closed-loop checkpoint selection and policy flags.
        specifications = {}
        for role, candidate, sizes in [("winner", winner_candidate, [20, 50, 100]),
                                       ("baseline_control", baseline, [50])]:
            for n in sizes:
                for seed in self.plan["replicate_seeds"]:
                    key = (candidate["name"], n, seed)
                    if key not in specifications:
                        specifications[key] = {"candidate": candidate, "train_episodes": n,
                                               "seed": seed, "roles": []}
                    specifications[key]["roles"].append(role)
        data_path = self.path(self.plan["replicate_dataset"])
        split_dir = self.path(self.plan["replicate_split_dir"])
        required = [data_path] + [split_dir / f"{name}.txt" for name in ["train_20", "train_50", "train_100", "valid", "test"]]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(f"Prepare frozen training data first: {path}")
        # Exact validation ID order must stay the same as screening.
        if (split_dir / "valid.txt").read_text(encoding="utf-8-sig").split() != self.path(self.plan["valid_split"]).read_text(encoding="utf-8-sig").split():
            raise ValueError("Replication validation IDs/order differ from screening")
        replicate_plan = {
            "campaign_sha256": digest(self.directory / "campaign.json"),
            "screen_selection_sha256": self.sha(self.directory / "selection.json"),
            "input_sha256": {self.relative(path): self.sha(path) for path in required},
            "models": list(specifications.values()), "final_outcomes_used": False,
            "execution_source_sha256": self.plan["execution_source_sha256"], "runtime_identity": self.plan["runtime_identity"],
        }
        freeze_json(self.directory / "replicate_plan.json", replicate_plan)
        recipe_configs = {}
        for recipe in sorted({item["candidate"]["recipe"] for item in specifications.values()}):
            config = read_json(self.path(self.plan["configs"][recipe]))
            config.update(dataset=self.plan["replicate_dataset"], split_dir=self.plan["replicate_split_dir"])
            path = self.directory / "configs" / f"replicate_{recipe}.json"
            freeze_json(path, config)
            recipe_configs[recipe] = path
        groups = {}
        for item in specifications.values():
            key = (item["candidate"]["recipe"], item["train_episodes"], item["seed"])
            groups.setdefault(key, []).append(item)
        records = []
        for (recipe, n, seed), items in groups.items():
            training = self.train(recipe, f"train_{n}", seed,
                                  self.directory / "replicate" / f"{recipe}_train{n}_seed{seed}",
                                  config_path=recipe_configs[recipe], adopt=True)
            selection_prefixes = []
            for item in items:
                candidate = item["candidate"]
                model_id = f"{candidate['name']}_train{n}_seed{seed}"
                prefix = "replicate_" + model_id
                selected = self.select_checkpoint(candidate, training, prefix)
                selection_prefixes.append(prefix)
                records.append({"model_id": model_id, "roles": item["roles"], "train_episodes": n, "seed": seed,
                                "training_output": self.relative(training), **selected})
            self.retain_selected(training, selection_prefixes)
        # The single demonstration weight is chosen by development scores before testing.
        deployment = min([row for row in records if "winner" in row["roles"] and row["train_episodes"] == 50],
                         key=lambda row: (-row["chosen"]["valid_summary"]["successes"],
                                          self.completion_mean(row["chosen"]["valid_summary"]), row["seed"]))
        frozen = {"schema_version": 1, "campaign_sha256": digest(self.directory / "campaign.json"),
                  "replicate_plan_sha256": self.sha(self.directory / "replicate_plan.json"),
                  "models": records, "deployment_model_id": deployment["model_id"],
                  "final_outcomes_used": False}
        freeze_json(self.directory / "replicate_selection.json", frozen)
        self.status["stages"]["replicate"] = {"status": "complete",
            "selection_sha256": self.sha(self.directory / "replicate_selection.json")}
        self.save()
        print(json.dumps({"replicate_complete": len(records), "deployment_model_id": deployment["model_id"]}), flush=True)

    def final(self):
        selected = self.stage_record("replicate", "replicate_selection.json", "selection_sha256")
        if self.sha(self.directory / "replicate_plan.json") != selected["replicate_plan_sha256"]:
            raise RuntimeError("Frozen replication plan changed before final evaluation")
        replicate_plan = read_json(self.directory / "replicate_plan.json")
        if self.sha(self.plan["final_split"]) != replicate_plan["input_sha256"][self.plan["final_split"]]:
            raise RuntimeError("Final holdout IDs changed after replication was frozen")
        checkpoint_hashes = {}
        for row in selected["models"]:
            chosen = row["chosen"]
            actual = self.sha(chosen["checkpoint"])
            if actual != chosen["checkpoint_sha256"]:
                raise RuntimeError(f"Selected checkpoint modified: {chosen['checkpoint']}")
            checkpoint_hashes[chosen["checkpoint"]] = actual
        final_inputs = [self.plan["final_dataset"], self.plan["final_split"], self.plan["random_holdout"]]
        protocol = {
            "schema_version": 1, "campaign_sha256": digest(self.directory / "campaign.json"),
            "replicate_selection_sha256": self.sha(self.directory / "replicate_selection.json"),
            "selected_checkpoint_sha256": checkpoint_hashes,
            "input_sha256": {path: self.sha(path) for path in final_inputs},
            "success_protocol": self.plan["success_protocol"],
            "holdout60_models": [row["model_id"] for row in selected["models"]],
            "random200_models": [row["model_id"] for row in selected["models"] if row["train_episodes"] == 50],
            "deployment_model_id_selected_before_final": selected["deployment_model_id"],
            "no_training_or_selection_after_final": True,
            "execution_source_sha256": self.plan["execution_source_sha256"], "runtime_identity": self.plan["runtime_identity"],
        }
        freeze_json(self.directory / "final_protocol.json", protocol)
        rows = []
        registry_rows = []
        for model in selected["models"]:
            model_id, chosen = model["model_id"], model["chosen"]
            record = {"model_id": model_id, "roles": model["roles"], "candidate": model["candidate"],
                      "train_episodes": model["train_episodes"], "seed": model["seed"],
                      "checkpoint": chosen["checkpoint"], "checkpoint_sha256": chosen["checkpoint_sha256"],
                      "step": chosen["step"], "policy_flags": model["policy_flags"]}
            for mode, label in [("holdout", "holdout60"), ("random_final", "random200")]:
                if label == "random200" and model["train_episodes"] != 50:
                    continue
                output = self.evaluate(f"final_{model_id}_{label}", chosen["checkpoint"],
                                       self.directory / "final" / model_id / label, model["policy_flags"], mode=mode)
                record[label] = {"output": self.relative(output), "summary": read_json(output / "summary.json"),
                                 "summary_sha256": self.sha(output / "summary.json")}
            rows.append(record)
            registry_rows.append({"method": model["candidate"], "demos": model["train_episodes"],
                "seed": model["seed"], "stage": "final", "checkpoint": chosen["checkpoint"],
                "checkpoint_sha256": chosen["checkpoint_sha256"],
                "evals": {("newholdout60" if label == "holdout60" else "random200"): record[label]["output"]
                          for label in ("holdout60", "random200") if label in record},
                "training_run": model["training_output"], "roles": model["roles"],
                "step": chosen["step"], "policy_flags": model["policy_flags"]})
            atomic_json(self.directory / "run_registry.json", {"schema_version": 1,
                "complete": len(rows) == len(selected["models"]),
                "final_protocol_sha256": self.sha(self.directory / "final_protocol.json"), "runs": registry_rows})
        aggregate = []
        for candidate, n in sorted({(row["candidate"], row["train_episodes"]) for row in rows}):
            for label in ("holdout60", "random200"):
                members = [row for row in rows if row["candidate"] == candidate and row["train_episodes"] == n and label in row]
                if not members:
                    continue
                rates = [row[label]["summary"]["success_rate"] for row in members]
                aggregate.append({"candidate": candidate, "train_episodes": n, "evaluation": label,
                                  "seeds": [row["seed"] for row in members], "success_rates": rates,
                                  "mean_success_rate": statistics.mean(rates),
                                  "std_success_rate_across_seeds": statistics.stdev(rates) if len(rates) > 1 else None,
                                  "minimum_seed_success_rate": min(rates)})
        result = {"schema_version": 1, "complete": True, "final_protocol_sha256": self.sha(self.directory / "final_protocol.json"),
                  "models": rows, "aggregates": aggregate, "no_model_selected_using_final_results": True,
                  "note": "Repeated initial states across seeds are correlated; no pooled independent-binomial claim."}
        freeze_json(self.directory / "final_results.json", result)
        self.status["stages"]["final"] = {"status": "complete", "results_sha256": self.sha(self.directory / "final_results.json")}
        self.save()
        print(json.dumps({"final_complete": len(rows), "results": "optimization/final_results.json"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["screen", "replicate", "final"], required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true", help="Validate config and show the frozen plan; execute no jobs")
    args = parser.parse_args()
    with campaign_lock(args.root / "optimization/.runner.lock"):
        campaign = Campaign(args.root, args.python, dry_run=args.dry_run)
        if args.dry_run:
            print(json.dumps({"stage": args.stage, "plan": campaign.plan}, indent=2, ensure_ascii=False))
            return
        if args.stage != "final" and (campaign.directory / "final_protocol.json").exists():
            raise RuntimeError("Final protocol is frozen; development and training stages cannot be reopened")
        try:
            campaign.status["current_stage"] = args.stage
            campaign.save()
            with prevent_system_sleep():
                getattr(campaign, args.stage)()
        except BaseException as exc:
            campaign.status["stages"][args.stage] = {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                                      "error": repr(exc), "updated_at": utc()}
            campaign.save()
            raise


if __name__ == "__main__":
    main()
