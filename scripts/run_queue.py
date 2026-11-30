#!/usr/bin/env python3
"""Run resumable notebook jobs from a YAML queue."""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Any

import yaml


def load_queue(path: Path) -> tuple[list[dict[str, Any]], Path]:
    """Load and validate queue jobs and resolve the status directory."""
    data = yaml.safe_load(path.read_text()) or {}
    jobs = data.get("jobs", [])
    names = [job["name"] for job in jobs]
    if len(names) != len(set(names)):
        raise ValueError("job names must be unique")
    known = set(names)
    for job in jobs:
        if any(parent not in known for parent in job.get("after", [])):
            raise ValueError(f"unknown dependency for {job['name']}")
    status_dir = Path(data.get("status_dir", f"execution_results/logs/queue/{path.stem}"))
    return jobs, status_dir


def ordered_jobs(jobs: list[dict[str, Any]], group: int | None = None) -> list[dict[str, Any]]:
    """Return jobs in stable priority order, respecting dependency order."""
    pending = [j for j in jobs if group is None or j.get("group") == group]
    result: list[dict[str, Any]] = []
    done: set[str] = set()
    while pending:
        local_names = {j["name"] for j in pending} | done
        ready = [j for j in pending if all(dep in done or dep not in local_names for dep in j.get("after", []))]
        if not ready:
            raise ValueError("dependency cycle or dependency assigned to another group")
        ready.sort(key=lambda j: (j.get("priority", 99), jobs.index(j)))
        job = ready[0]
        result.append(job)
        done.add(job["name"])
        pending.remove(job)
    return result


def read_status(path: Path) -> dict[str, Any] | None:
    """Read a job status record if present."""
    return json.loads(path.read_text()) if path.exists() else None


def wait_for_dependencies(dependencies: list[str], status_dir: Path,
                          sleeper: Callable[[float], None] | None = None) -> bool:
    """Wait for dependency records; return false if any dependency failed."""
    while dependencies:
        states = {name: read_status(status_dir / f"{name}.json") for name in dependencies}
        if any(record and record.get("state") == "FAILED" for record in states.values()):
            return False
        if all(record and record.get("state") == "DONE" for record in states.values()):
            return True
        (sleeper or time.sleep)(60)
    return True


def skipped_dependency(job: dict[str, Any], status_dir: Path) -> dict[str, Any]:
    """Persist a skip record when a prerequisite failed."""
    status_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone().isoformat()
    record = {"state": "SKIPPED_DEP", "start_time": now, "end_time": now,
              "exit_code": None, "log_path": None, "git_revision": None,
              "host": socket.gethostname(), "pid": os.getpid()}
    (status_dir / f"{job['name']}.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def process_job(job: dict[str, Any], status_dir: Path, retry_failed: bool,
                runner: Callable[..., Any] = subprocess.run) -> dict[str, Any]:
    """Skip completed jobs or execute one job and persist its status."""
    status_path = status_dir / f"{job['name']}.json"
    previous = read_status(status_path)
    if previous and previous.get("state") == "DONE":
        return previous
    if previous and previous.get("state") == "RUNNING":
        pid = previous.get("pid")
        try:
            os.kill(pid, 0)
            return previous
        except (OSError, TypeError):
            previous["state"] = "FAILED"
            previous["end_time"] = datetime.now().astimezone().isoformat()
            previous["exit_code"] = previous.get("exit_code", 1)
            status_path.write_text(json.dumps(previous, indent=2) + "\n")
    if previous and previous.get("state") == "FAILED" and not retry_failed:
        return previous
    status_dir.mkdir(parents=True, exist_ok=True)
    group = job.get("group", 0)
    overrides = dict(job.get("overrides", {}))
    if job.get("gpu", False):
        overrides["GPU_GROUP"] = group
    env = os.environ.copy()
    env["RUN_NAME"] = job["name"]
    log_path = f"execution_results/logs/notebook_runs/{Path(job['notebook']).stem}__{job['name']}.log"
    started = datetime.now().astimezone()
    record = {"state": "RUNNING", "start_time": started.isoformat(), "end_time": None,
              "exit_code": None, "log_path": log_path, "git_revision": subprocess.run(
                  ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip(),
              "host": socket.gethostname(), "pid": os.getpid()}
    status_path.write_text(json.dumps(record, indent=2) + "\n")
    cmd = ["bash", "scripts/run_notebook.sh", job["notebook"], *[f"{k}={_yaml_value(v)}" for k, v in overrides.items()]]
    result = runner(cmd, env=env, check=False)
    record.update({"state": "DONE" if result.returncode == 0 else "FAILED",
                   "end_time": datetime.now().astimezone().isoformat(), "exit_code": result.returncode})
    status_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def _yaml_value(value: Any) -> str:
    """Format a YAML scalar for the notebook flag parser."""
    return repr(value)


def run_queue(jobs: list[dict[str, Any]], status_dir: Path, group: int | None = None,
              only: set[str] | None = None, retry_failed: bool = False,
              runner: Callable[..., Any] = subprocess.run) -> list[tuple[str, dict[str, Any], float]]:
    """Execute selected jobs in dependency order and summarize outcomes."""
    selected = [j for j in jobs if only is None or j["name"] in only]
    names = {j["name"] for j in selected}
    for job in selected:
        missing = set(job.get("after", [])) - names
        if missing:
            # Dependencies outside --only must already be DONE.
            for dep in missing:
                state = read_status(status_dir / f"{dep}.json")
                if not state or state.get("state") != "DONE":
                    raise ValueError(f"--only requires completed dependency {dep}")
    groups = [group] if group is not None else sorted({j.get("group", 0) for j in selected})
    summary = []
    for group_id in groups:
        for job in ordered_jobs([j for j in selected if j.get("group", 0) == group_id], group_id):
            started = time.monotonic()
            if wait_for_dependencies(job.get("after", []), status_dir):
                status = process_job(job, status_dir, retry_failed, runner)
            else:
                status = skipped_dependency(job, status_dir)
            summary.append((job["name"], status, (time.monotonic() - started) / 60))
    return summary


def main() -> int:
    """Parse CLI options and run the selected queue."""
    parser = argparse.ArgumentParser()
    parser.add_argument("queue", type=Path)
    parser.add_argument("--group", type=int)
    parser.add_argument("--only")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    jobs, status_dir = load_queue(args.queue)
    selected = [j for j in jobs if args.only is None or j["name"] in set(args.only.split(","))]
    groups = [args.group] if args.group is not None else sorted({j.get("group", 0) for j in selected})
    if args.dry_run:
        for group_id in groups:
            print(f"GPU group {group_id}")
            for job in ordered_jobs([j for j in selected if j.get("group", 0) == group_id], group_id):
                overrides = dict(job.get("overrides", {}))
                if job.get("gpu", False):
                    overrides["GPU_GROUP"] = group_id
                print(f"  {job['name']}: {job['notebook']} {overrides}")
        return 0
    summary = run_queue(jobs, status_dir, args.group,
                        set(args.only.split(",")) if args.only else None, args.retry_failed)
    for name, status, minutes in summary:
        print(f"{name} {status['state']} {minutes:.2f} min")
    return int(any(status["state"] == "FAILED" for _, status, _ in summary))


if __name__ == "__main__":
    sys.exit(main())
