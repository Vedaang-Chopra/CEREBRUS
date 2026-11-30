"""Pure tests for gold-box patch selection and evidence recall."""

import json

import pandas as pd
import torch

from adaloop.analysis.evidence import evidence_examples, evidence_tables
from adaloop.core.tokens.evidence_select import evidence_recall, gold_box_select, resume_state
from adaloop.data.textvqa import _ocr_boxes


def test_gold_box_select_keeps_count_and_fills_uniformly():
    kept = gold_box_select((2, 3), [(0.0, 0.0, 1 / 3, 1 / 2)], 4, (60, 40), 20, seed=17)
    assert kept.numel() == 4
    assert 0 in kept.tolist()
    assert kept.tolist() == gold_box_select((2, 3), [(0.0, 0.0, 1 / 3, 1 / 2)], 4,
                                            (60, 40), 20, seed=17).tolist()


def test_gold_box_select_chooses_highest_overlap_when_over_budget():
    kept = gold_box_select((2, 3), [(0.0, 0.0, 2 / 3, 1 / 2)], 1, (60, 40), 20)
    assert kept.tolist() == [0]


def test_evidence_recall_hand_grid():
    coverage = torch.tensor([[0.0, 0.5, 1.0], [0.0, 0.0, 0.25]])
    assert evidence_recall(coverage, torch.tensor([1, 2, 5])) == 1.0
    assert evidence_recall(coverage, torch.tensor([0, 1, 4])) == 1 / 3
    assert torch.isnan(torch.tensor(evidence_recall(torch.zeros(2, 3), torch.tensor([0]))))


def test_textvqa_ocr_boxes_only_accept_normalized_coordinates():
    assert _ocr_boxes({"ocr_info": [{"bbox": [0.1, 0.2, 0.4, 0.5]}]}) == [(0.1, 0.2, 0.4, 0.5)]
    assert _ocr_boxes({"ocr_info": [{"bbox": [10, 5, 40, 25]}]}, (100, 50)) == [(0.1, 0.1, 0.4, 0.5)]


def test_analysis_fills_full_correct_after_partial_run_and_picks_examples(tmp_path):
    rows = [
        {"dataset": "screenspot", "item_id": "right", "condition": "full", "oracle": False,
         "correct": 1.0, "full_correct": None, "evidence_recall": 1.0, "attention_mass_in_box": 0.5,
         "attention_lift": 2.0, "attention_pointing": 1.0, "flops_vit": 10, "flops_selector": 1, "flops_prefill": 10,
         "flops_decode": 10, "flops_total": 31},
        {"dataset": "screenspot", "item_id": "right", "condition": "divprune", "oracle": False,
         "correct": 0.0, "full_correct": None, "evidence_recall": 0.5, "attention_mass_in_box": 0.5,
         "attention_lift": 2.0, "attention_pointing": 1.0, "flops_vit": 10, "flops_selector": 1, "flops_prefill": 5,
         "flops_decode": 5, "flops_total": 21, "image_path": "sample.png", "boxes": [],
         "grid_hw": [1, 1], "kept_indices": [0], "attention": [1.0]},
        {"dataset": "screenspot", "item_id": "wrong", "condition": "full", "oracle": False,
         "correct": 0.0, "full_correct": None, "evidence_recall": 1.0, "attention_mass_in_box": 0.5,
         "attention_lift": 2.0, "attention_pointing": 1.0, "flops_vit": 10, "flops_selector": 1, "flops_prefill": 10,
         "flops_decode": 10, "flops_total": 31},
        {"dataset": "screenspot", "item_id": "wrong", "condition": "divprune", "oracle": False,
         "correct": 0.0, "full_correct": None, "evidence_recall": 0.0, "attention_mass_in_box": 0.5,
         "attention_lift": 2.0, "attention_pointing": 1.0, "flops_vit": 10, "flops_selector": 1, "flops_prefill": 5,
         "flops_decode": 5, "flops_total": 21, "image_path": "sample.png", "boxes": [],
         "grid_hw": [1, 1], "kept_indices": [0], "attention": [1.0]},
    ]
    (tmp_path / "screenspot.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    tables = evidence_tables({"bootstrap_samples": 100, "seed": 1}, tmp_path)
    div = tables["accuracy_full_correct"].query("condition == 'divprune'")
    assert div.n.tolist() == [1] and div.accuracy.tolist() == [0.0]
    examples = evidence_examples(pd.DataFrame(rows), n=1)
    assert set(examples.success) == {True, False}


def test_resume_state_normalizes_saved_jsonl_item_ids(tmp_path):
    path = tmp_path / "tiny.jsonl"
    path.write_text('{"item_id": 17, "condition": "full", "correct": 1.0}\n'
                    '{"item_id": 17, "condition": "random", "correct": 0.0}\n')
    saved = [json.loads(line) for line in path.read_text().splitlines()]
    done, saved_full = resume_state(saved)
    item_id = "17"
    assert (str(item_id), "full") in done
    assert (str(item_id), "random") in done
    assert saved_full[str(item_id)] == 1.0
