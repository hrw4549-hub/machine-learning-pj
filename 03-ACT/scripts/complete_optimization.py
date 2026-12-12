"""One-shot local finalization after the existing campaign finishes.

This never launches or resumes training. It waits only for an identified launcher,
then runs the existing deliverable commands sequentially. No scheduler or notifier
is installed. Runtime logs live under delivery/, outside the archive inventory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
POLL_SECONDS = 5


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_hashed(path):
    data = Path(path).read_bytes()
    return json.loads(data.decode("utf-8-sig")), hashlib.sha256(data).hexdigest()


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def timestamp(value):
    value = re.sub(r"(\.\d{6})\d+(?=Z|[+-])", r"\1", value)
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Launcher timestamps must include their UTC offset")
    return result.timestamp()


def ensure_budget(deadline):
    remaining = deadline - time.time() - 30
    if remaining <= 0:
        raise TimeoutError("Original campaign deadline reached; no further work is allowed")
    return remaining


def process_identity(pid, timeout=10):
    """CIM exposes creation time and command line, so a recycled PID is rejected."""
    if os.name != "nt":
        raise RuntimeError("--wait-launcher currently requires Windows CIM process identity")
    pid = int(pid)
    if pid <= 0:
        raise ValueError("Launcher PID must be positive")
    code = ("$ErrorActionPreference='Stop'; "
            f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; "
            "if ($null -eq $p) { 'null' } else { "
            "[pscustomobject]@{pid=[int]$p.ProcessId; name=$p.Name; command_line=$p.CommandLine; "
            "created_utc=$p.CreationDate.ToUniversalTime().ToString('o')} | ConvertTo-Json -Compress }")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", code],
        check=True, capture_output=True, text=True, encoding="utf-8-sig", timeout=timeout,
        creationflags=subprocess.CREATE_NO_WINDOW)
    return json.loads(result.stdout)


def validate_launcher(root, receipt, identity):
    expected = (root / "scripts/launch_optimization.ps1").resolve()
    if Path(receipt["script"]).resolve() != expected:
        raise ValueError("Receipt is not for this project's existing launcher")
    if identity is None:
        return
    match = re.search(r'(?:^|\s)-File\s+(?:"([^"]+)"|([^\s]+))',
                      identity.get("command_line") or "", flags=re.IGNORECASE)
    if (identity["pid"] != int(receipt["pid"])
            or identity.get("name", "").lower() not in {"powershell.exe", "pwsh.exe"}
            or not match or Path(match.group(1) or match.group(2)).resolve() != expected
            or abs(timestamp(identity["created_utc"]) - timestamp(receipt["started_utc"])) > 10):
        raise RuntimeError("Live PID does not match the launcher receipt's script and creation time")


def wait_launcher(root, receipt, deadline, record, save):
    ensure_budget(deadline)
    initial = process_identity(receipt["pid"], timeout=min(10, ensure_budget(deadline)))
    validate_launcher(root, receipt, initial)
    record.update(identity=initial, status="waiting" if initial else "already_exited", checked_utc=utc())
    save()
    while initial is not None:
        time.sleep(min(POLL_SECONDS, ensure_budget(deadline)))
        current = process_identity(receipt["pid"], timeout=min(10, ensure_budget(deadline)))
        if current is None:
            break
        if current != initial:
            raise RuntimeError("Launcher PID identity changed while waiting; no completion commands launched")
    record.update(status="exited", finished_utc=utc())
    save()


def final_gate(root):
    """Read only gate metadata; no evaluation files are opened before completion."""
    path = root / "optimization/run_registry.json"
    registry = read(path) if path.is_file() else {}
    if registry.get("complete") is not True:
        raise RuntimeError("Final registry is incomplete; deliverable commands were not launched")
    path = root / "optimization/status.json"
    status = read(path) if path.is_file() else {}
    if status.get("stages", {}).get("final", {}).get("status") != "complete" or status.get("active_job"):
        raise RuntimeError("Final stage is incomplete or a campaign job is active")
    return {"registry_sha256": sha256(root / "optimization/run_registry.json"),
            "status_sha256": sha256(path)}


def planned_commands(root, output, review_existing_replay=False):
    python = root / ".venv-repro" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    steps = [("training_curves", "plot_optimization_training.py", ["--stage", "all"]),
             ("report", "summarize_optimization.py", []),
             ("evidence_audit", "verify_optimization_evidence.py", []),
             ("demo_replay", "create_optimization_demo.py", ["--review-existing-replay"] if review_existing_replay else []),
             ("package", "package_optimization.py", ["--output", str(output)]),
             ("verify_archive", "package_optimization.py", ["--verify-archive", str(output)])]
    return [{"name": name, "command": [str(python), str(root / "scripts" / script), *args]}
            for name, script, args in steps]


def stop_owned_tree(process):
    """A demo subprocess can own an evaluator child; terminate the entire owned tree."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        result = subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode and process.poll() is None:
            raise RuntimeError(f"Could not stop owned process tree {process.pid}: {result.stderr!r}")
    else:
        import signal
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


def run_step(root, row, directory, campaign, save):
    allowed = min(ensure_budget(campaign["deadline_epoch"]), campaign["max_job_seconds"] - 30)
    if allowed <= 0:
        raise TimeoutError("Single-process time budget is exhausted")
    log = directory / (row["name"] + ".log")
    started = time.monotonic()
    row.update(status="running", started_utc=utc(), log=str(log), allowed_seconds=allowed)
    save()
    process = None
    try:
        with log.open("xb") as stream:
            options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
            process = subprocess.Popen(row["command"], cwd=root, stdout=stream, stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"), **options)
            row["pid"] = process.pid
            save()
            while process.poll() is None:
                remaining = allowed - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError(f"Completion step exceeded its time budget: {row['name']}")
                ensure_budget(campaign["deadline_epoch"])
                try:
                    process.wait(timeout=min(2, remaining))
                except subprocess.TimeoutExpired:
                    pass
            row["returncode"] = process.returncode
            if process.returncode:
                raise RuntimeError(f"Completion step {row['name']} exited {process.returncode}; inspect {log}")
            if time.monotonic() - started >= allowed:
                raise TimeoutError(f"Completion step finished beyond its time budget: {row['name']}")
            ensure_budget(campaign["deadline_epoch"])
        row["status"] = "complete"
    except BaseException as error:
        row.update(status="failed", error=repr(error))
        if process is not None:
            try:
                stop_owned_tree(process)
            except Exception as stop_error:
                row["termination_error"] = repr(stop_error)
            try:
                row["returncode"] = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                row["returncode"] = process.poll()
        raise
    finally:
        row.update(finished_utc=utc(), elapsed_seconds=time.monotonic() - started)
        if log.is_file():
            row["log_sha256"] = sha256(log)
        save()


def run_steps(root, state, directory, campaign, save):
    for row in state["steps"]:
        ensure_budget(campaign["deadline_epoch"])
        if (final_gate(root) != state["final_gate"]
                or sha256(root / "optimization/campaign.json") != state["campaign_sha256"]):
            raise ValueError("Frozen campaign metadata changed during completion")
        if any(sha256(root / path) != expected for path, expected in state["source_sha256"].items()):
            raise ValueError("A completion script changed after this attempt started")
        run_step(root, row, directory, campaign, save)


def verify_package_receipt(output, registry_sha):
    """Bind the CLI's verified receipt to this exact archive and final registry."""
    output = output.resolve()
    actual = {"path": str(output), "bytes": output.stat().st_size, "sha256": sha256(output)}
    receipt, receipt_sha = read_hashed(Path(str(output) + ".receipt.json"))
    recorded_path = Path(receipt.get("archive", ""))
    if (not recorded_path.is_absolute() or recorded_path.resolve() != output
            or receipt.get("bytes") != actual["bytes"] or receipt.get("sha256") != actual["sha256"]
            or receipt.get("final_registry_sha256") != registry_sha
            or receipt.get("crc_and_sha256_verified") is not True):
        raise ValueError("Archive path, bytes, SHA256 or final registry differs from its verification receipt")
    actual["receipt_sha256"] = receipt_sha
    return actual


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dry-run", action="store_true", help="Show planned commands only; no wait, GPU or outcome reads")
    parser.add_argument("--wait-launcher", type=Path, help="Receipt for the existing launcher to wait for; never relaunches it")
    parser.add_argument("--review-existing-replay", action="store_true", help="Pass explicit outcome-only review to the demo step; no replay rerun")
    parser.add_argument("--output", type=Path, default=Path("C:/Users/legion/Desktop/PJ7_Task3_Optimized.zip"))
    args = parser.parse_args(argv)
    root, output = args.root.resolve(), args.output.resolve()
    if output.suffix.lower() != ".zip":
        raise ValueError("--output must be a .zip path")
    campaign_path = root / "optimization/campaign.json"
    campaign, campaign_sha = read_hashed(campaign_path)
    if (campaign["deadline_epoch"] - campaign["started_epoch"] > 72 * 3600 + 1
            or not 0 < campaign["max_job_seconds"] <= 12 * 3600):
        raise ValueError("Campaign exceeds the authorized original 72-hour / 12-hour limits")
    commands = planned_commands(root, output, args.review_existing_replay)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "commands": commands, "wait_launcher": str(args.wait_launcher) if args.wait_launcher else None,
            "deadline_utc": datetime.fromtimestamp(campaign["deadline_epoch"], timezone.utc).isoformat(),
            "gpu_launched": False, "sealed_outcomes_opened": False, "files_written": False}, ensure_ascii=False, indent=2))
        return 0
    ensure_budget(campaign["deadline_epoch"])
    python = Path(commands[0]["command"][0])
    if Path(sys.executable).resolve() != python.resolve():
        raise RuntimeError(f"Use the exact clean campaign interpreter: {python}")
    if "include-system-site-packages = false" not in (python.parent.parent / "pyvenv.cfg").read_text(encoding="utf-8"):
        raise RuntimeError("The completion interpreter must be an independent clean virtual environment")
    for path in [output, output.with_name(output.name + ".partial"),
                 *[Path(str(output) + suffix) for suffix in (".manifest.json", ".sha256", ".receipt.json")]]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing delivery: {path}")
    spec = importlib.util.spec_from_file_location("completion_runner", root / "scripts/run_optimization.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    work = root / "delivery/optimization_completion"
    with runner.campaign_lock(work / ".lock"), runner.prevent_system_sleep():
        directory = work / (datetime.now(timezone.utc).strftime("attempt_%Y%m%dT%H%M%S_%fZ_") + str(os.getpid()))
        directory.mkdir(parents=True, exist_ok=False)
        state_path = directory / "status.json"
        sources = {str(path.relative_to(root)): sha256(path) for path in
                   {Path(row["command"][1]) for row in commands} | {root / "scripts/run_optimization.py", Path(__file__).resolve()}}
        state = {"schema_version": 1, "status": "starting", "pid": os.getpid(), "started_utc": utc(),
            "campaign_sha256": campaign_sha, "deadline_epoch": campaign["deadline_epoch"],
            "source_sha256": sources, "steps": [dict(row, status="pending") for row in commands], "output": str(output)}
        def save():
            runner.atomic_json(state_path, state)
            runner.atomic_json(work / "latest.json", {"status_path": str(state_path), "status": state["status"], "updated_utc": utc()})
        save()
        try:
            if args.wait_launcher:
                receipt_path = args.wait_launcher.resolve()
                receipt, receipt_sha = read_hashed(receipt_path)
                state["launcher"] = {"receipt": str(receipt_path), "receipt_sha256": receipt_sha}
                state["status"] = "waiting_for_existing_launcher"
                wait_launcher(root, receipt, campaign["deadline_epoch"], state["launcher"], save)
                if sha256(receipt_path) != state["launcher"]["receipt_sha256"]:
                    raise ValueError("Launcher receipt changed while waiting")
            state["final_gate"] = final_gate(root)
            if runner.runtime_identity(str(python)) != campaign["runtime_identity"]:
                raise RuntimeError("Clean runtime differs from the original frozen campaign")
            state["status"] = "running"
            save()
            run_steps(root, state, directory, campaign, save)
            state["archive"] = verify_package_receipt(output, state["final_gate"]["registry_sha256"])
            ensure_budget(campaign["deadline_epoch"])
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="failed", error=repr(error))
            raise
        finally:
            state["finished_utc"] = utc()
            save()
        print(json.dumps({"status": state["status"], "status_path": str(state_path), "archive": state["archive"]}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Completion pipeline stopped: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2)
