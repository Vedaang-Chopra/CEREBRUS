"""Dataset inventory and local judge-verifier checks with fake saved data."""
import json
import re
from pathlib import Path

from adaloop import api
from adaloop.data.splits import manifest_hash


def _manifest(root: Path, name: str, dataset: str, item_ids: list[str]) -> None:
    splits = {"ctrl_train": item_ids[:1], "dev": item_ids, "test": item_ids[:1]}
    data = {"dataset": dataset, "splits": splits, "images": splits, "hash": manifest_hash(splits)}
    (root / "configs" / "splits" / name).write_text(json.dumps(data))


def _settings(root: Path) -> dict:
    (root / "configs" / "sets.yaml").write_text(
        "n_b: 2\nmanifest_dir: configs/splits\nmain_manifests:\n  - mvp_gqa.json\n"
        "extra_manifest_glob: extra_*.json\nmain_result: grid_main\nextra_result: grid_extra\n"
        "judge_prompt_config: configs/judge.yaml\njudge_endpoint:\n"
        "  url: http://localhost:8001/v1/chat/completions\n  model: qwen3.8-27b\n  timeout: 3\n  max_tokens: 8\n"
    )
    (root / "configs" / "results.yaml").write_text("grid_main:\n  - mvp/grid\ngrid_extra:\n  - mvp/extra\n")
    (root / "configs" / "judge.yaml").write_text(
        "judge:\n  system: judge answers\n  user: 'Question: {question}\\nReference answers: {answers}\\nCandidate answer: {pred}'\n"
    )
    return api.load_config(root / "configs" / "sets.yaml")


def test_dataset_table_names_manifest_and_saved_coverage(tmp_path: Path) -> None:
    (tmp_path / "configs" / "splits").mkdir(parents=True)
    _settings(tmp_path)
    _manifest(tmp_path, "mvp_gqa.json", "lmms-lab-encoder/GQA", ["g1", "g2"])
    _manifest(tmp_path, "extra_judge.json", "fake/judge", ["j1", "j2"])
    main = tmp_path / "execution_results" / "mvp" / "grid"
    main.mkdir(parents=True)
    rows = [{"benchmark": "gqa", "item_id": item_id, "split": "dev", "model_variant": "base", "rerun_id": 0,
             "k": 1.0, "R": 1, "correct": 1.0, "grader": "exact", "flops_total": 1,
             "batch_size": 8, "gpu_type": "fake", "config_hash": "x"} for item_id in ["g1", "g2"]]
    (main / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    table = api.dataset_table(tmp_path)

    gqa = table.set_index("dataset").loc["gqa"]
    assert gqa["source_repo"] == "lmms-lab-encoder/GQA"
    assert gqa["items_dev"] == 2 and gqa["grader"] == "exact"
    assert gqa["saved_rows"] == 2 and gqa["k_x_R_cells"] == "1 x 1 (1)"
    assert gqa["gpu"] == "fake" and gqa["batch_size"] == "8"
    judge = table.set_index("dataset").loc["judge"]
    assert judge["coverage"] == "missing" and judge["grader"] == "not saved"
    print("PASS datasets: one row per manifest names source, splits, graders, and saved coverage")


def test_check_judge_verifiers_uses_openai_payload(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    settings = _settings(tmp_path)
    seen = []
    replies = iter(["Yes, that is correct.", "no, it is wrong."])

    class Response:
        def read(self) -> bytes:
            return json.dumps({"choices": [{"message": {"content": next(replies)}}]}).encode()

    def opener(request, timeout: int) -> Response:
        seen.append((request, timeout))
        return Response()

    set_a = {"rows": [{"benchmark": "judge", "item_id": "j1", "grader": "judge", "question": "What?",
                       "answers": ["blue"]}]}
    records = api.check_judge_verifiers(set_a, settings, tmp_path, opener)

    assert records == [{"dataset": "judge", "item_id": "j1", "right_answer": "blue", "right_reply": "Yes, that is correct.",
                        "right_verdict": "yes", "wrong_answer": "not the gold answer", "wrong_reply": "no, it is wrong.",
                        "wrong_verdict": "no", "status": "PASS"}]
    payload = json.loads(seen[0][0].data.decode())
    assert len(seen) == 2 and seen[0][1] == 3
    assert payload["model"] == "qwen3.8-27b"
    assert payload["max_tokens"] == 8
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    print("PASS datasets: judge verifier sends right and wrong answers through the fake opener")


def test_check_judge_verifiers_rejects_wrong_or_invalid_replies(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    settings = _settings(tmp_path)
    set_a = {"rows": [{"benchmark": "judge", "item_id": "j1", "grader": "judge", "question": "What?",
                       "answers": ["blue"]}]}

    def check(replies: list[str]) -> dict:
        class Response:
            def read(self) -> bytes:
                return json.dumps({"choices": [{"message": {"content": replies.pop(0)}}]}).encode()

        return api.check_judge_verifiers(set_a, settings, tmp_path, lambda request, timeout: Response())[0]

    assert check(["yes", "yes"])["status"] == "FAIL"
    assert check(["maybe", "no"])["status"] == "INVALID"
    assert check(["yes", ""])["status"] == "INVALID"
    print("PASS datasets: judge rows require yes for right, no for wrong, and readable replies")


def test_check_judge_verifiers_marks_malformed_responses_invalid(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    settings = _settings(tmp_path)
    set_a = {"rows": [{"benchmark": "judge", "item_id": "j1", "grader": "judge", "question": "What?",
                       "answers": ["blue"]}]}

    def check(payloads: list[bytes]) -> dict:
        class Response:
            def read(self) -> bytes:
                return payloads.pop(0)

        return api.check_judge_verifiers(set_a, settings, tmp_path, lambda request, timeout: Response())[0]

    assert check([b"not json", b'{"choices": [{"message": {"content": "no"}}]}'])["status"] == "INVALID"
    assert check([b'{"choices": [{}]}', b'{"choices": [{"message": {"content": "no"}}]}'])["status"] == "INVALID"
    assert check([b'{"choices": "wrong"}', b'{"choices": [{"message": {"content": "no"}}]}'])["status"] == "INVALID"
    assert check([b'{"choices": [{"message": {"content": 1}}]}', b'{"choices": [{"message": {"content": "no"}}]}'])["status"] == "INVALID"
    print("PASS datasets: malformed successful judge responses produce INVALID records")


def test_dataset_notebooks_are_static_and_use_public_api() -> None:
    root = Path(__file__).resolve().parents[2]
    names = ("01_set_a", "02_set_b", "03_set_c", "04_verifiers", "05_datasets")
    for name in names:
        notebook = json.loads((root / "notebooks" / "00_dataset_prep" / f"{name}.ipynb").read_text())
        code_cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        for source in code_cells:
            compile("\n".join(line for line in source.splitlines() if not line.startswith("%")), name, "exec")
        api_names = set(re.findall(r"api\.([A-Za-z_][A-Za-z0-9_]*)", "\n".join(code_cells)))
        assert all(hasattr(api, api_name) for api_name in api_names)
    print("PASS datasets: notebooks parse, code cells compile, and every api call exists")
