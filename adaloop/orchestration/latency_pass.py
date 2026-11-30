"""Resumable batch-one latency measurements for configured cells."""
import json
from pathlib import Path
from typing import Mapping, Sequence

from adaloop.core.cost.flops import cost_params, row_flops
from adaloop.orchestration.compare import row_latency
from adaloop.orchestration.evaluate import evaluate_item, read_results
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM


def run_latency_pass(vlm: LoadedVLM, items_by_dataset: Mapping[str, Sequence[Item]], cfg: dict,
                     out_path: str | Path) -> list[dict]:
    """Measure configured cells on up to latency_items per dataset; append missing rows to JSONL."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_results(path) if path.is_file() else []
    done = {(row["dataset"], str(row["item_id"]), row["method"], row.get("k"), row["R"]) for row in existing}
    params = cost_params(vlm.model)
    written = []
    with path.open("a") as handle:
        for dataset, dataset_items in items_by_dataset.items():
            for cell in cfg["latency"]["cells"]:
                cell_cfg = {**cfg, "compressor": cell["method"], "k": cell["k"]}
                for item in list(dataset_items)[:cfg["latency_items"]]:
                    key = (dataset, str(item.item_id), cell["method"], cell["k"], cell["R"])
                    if key in done:
                        continue
                    row = evaluate_item(vlm, item, cell_cfg, cell["R"])
                    row.update(row_flops(params, row))
                    row.update(dataset=dataset, method=cell["method"], k=cell["k"], R=cell["R"],
                               rerun_id=0, batch_size=1,
                               run_tag=cfg.get("run_tag"),
                               vit_in_generate=cell["method"] in ("none", "lowres"),
                               latency_s=row_latency(row),
                               decode_s=row["generate_s"] - (row["ttft_s"] or 0.0))
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                    written.append(row)
                    done.add(key)
    return written
