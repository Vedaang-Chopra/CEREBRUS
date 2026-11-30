"""Pure queue scheduling and resume tests."""
import json
import ast
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.run_queue import _yaml_value, ordered_jobs, process_job, run_queue


def test_dependency_order():
    jobs = [{"name": "later", "priority": 0, "after": ["first"]}, {"name": "first", "priority": 5}]
    assert [job["name"] for job in ordered_jobs(jobs)] == ["first", "later"]


def test_done_is_skipped(tmp_path):
    status = tmp_path / "done.json"
    status.write_text(json.dumps({"state": "DONE"}))
    called = []
    result = process_job({"name": "done", "group": 0}, tmp_path, False,
                         lambda *a, **k: called.append(a))
    assert result["state"] == "DONE"
    assert not called


def test_failed_requires_retry(tmp_path):
    (tmp_path / "job.json").write_text(json.dumps({"state": "FAILED", "exit_code": 1}))
    calls = []
    fake = lambda *a, **k: calls.append((a, k)) or type("Result", (), {"returncode": 0})()
    skipped = process_job({"name": "job", "notebook": "x.ipynb", "group": 2}, tmp_path, False, fake)
    assert skipped["state"] == "FAILED" and not calls
    done = process_job({"name": "job", "notebook": "x.ipynb", "group": 2, "gpu": True}, tmp_path, True, fake)
    assert done["state"] == "DONE"
    assert "GPU_GROUP=2" in calls[0][0][0]
    assert calls[0][1]["env"]["RUN_NAME"] == "job"


def test_override_values_are_python_literals():
    for value, expected in [("B", "B"), (None, None), (True, True), (3, 3), (2.5, 2.5)]:
        rendered = _yaml_value(value)
        assert ast.literal_eval(rendered) == expected


def test_cpu_job_has_no_gpu_group_flag(tmp_path):
    calls = []
    fake = lambda *a, **k: calls.append(a) or type("Result", (), {"returncode": 0})()
    process_job({"name": "cpu", "notebook": "cpu.ipynb", "group": 2, "gpu": False}, tmp_path, False, fake)
    assert not any(flag.startswith("GPU_GROUP=") for flag in calls[0][0])


def test_stale_running_becomes_failed(tmp_path, monkeypatch):
    (tmp_path / "stale.json").write_text(json.dumps({"state": "RUNNING", "pid": 999999999}))
    monkeypatch.setattr("scripts.run_queue.os.kill", lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()))
    fake = lambda *a, **k: type("Result", (), {"returncode": 0})()
    result = process_job({"name": "stale", "notebook": "x.ipynb", "group": 0}, tmp_path, True, fake)
    assert result["state"] == "DONE"
    assert json.loads((tmp_path / "stale.json").read_text())["state"] == "DONE"


def test_cross_group_wait_and_skip_failed_dependency(tmp_path, monkeypatch):
    from scripts import run_queue as queue_module

    dependency = tmp_path / "gpu_job.json"
    dependency.write_text(json.dumps({"state": "RUNNING"}))
    sleeps = []

    def finish_dependency(seconds):
        sleeps.append(seconds)
        dependency.write_text(json.dumps({"state": "DONE"}))

    monkeypatch.setattr(queue_module.time, "sleep", finish_dependency)
    jobs = [
        {"name": "gpu_job", "notebook": "gpu.ipynb", "group": 0},
        {"name": "cpu_job", "notebook": "cpu.ipynb", "group": 1, "after": ["gpu_job"]},
    ]
    calls = []
    fake = lambda *a, **k: calls.append(a) or type("Result", (), {"returncode": 0})()
    summary = run_queue(jobs, tmp_path, group=1, runner=fake)
    assert sleeps == [60]
    assert summary[0][1]["state"] == "DONE"
    assert calls

    dependency.write_text(json.dumps({"state": "FAILED"}))
    calls.clear()
    summary = run_queue(jobs, tmp_path, group=1, runner=fake)
    assert summary[0][1]["state"] == "SKIPPED_DEP"
    assert not calls
    assert json.loads((tmp_path / "cpu_job.json").read_text())["state"] == "SKIPPED_DEP"
