"""Run the resumable P-versus-T thinking batch for notebook 02."""
from collections.abc import Sequence
from pathlib import Path

R = 3
BATCH_SIZE = 1
BENCHMARKS = ("gqa", "textvqa")


def variant_configs(cfg: dict) -> dict[str, dict]:
    """Return the P and T config copies used by the thinking comparison."""
    return {
        "P": {"answer_prefill": cfg["no_think_prefill"]},
        "T": {"answer_prefill": None, "reasoning_effort": cfg["reasoning_effort"], "think_budget": cfg["think_budget"]},
    }


def output_paths(root: Path, cfg: dict, n_items: int, out_name: str, api) -> list[Path]:
    """Return the four resumable JSONL paths for one P-versus-T batch."""
    paths = []
    for variant, changes in variant_configs(cfg).items():
        run_cfg = {**cfg, **changes, "res_px": cfg["res_px"]}
        for benchmark in BENCHMARKS:
            name = f"{benchmark}_dev_n{n_items}_res{cfg['res_px']}_R{R}_{variant}_b{BATCH_SIZE}_{api.config_hash(run_cfg)}.jsonl"
            paths.append(root / cfg["out_dir"] / out_name / name)
    return paths


def all_rows_exist(paths: Sequence[Path], n_items: int, api) -> bool:
    """Return whether every expected result file already contains its complete batch."""
    return all(path.is_file() and len(api.read_results(path)) == n_items for path in paths)


def run_thinking_batch(root: Path, cfg: dict, n_copies: int, n_items: int, out_name: str, api,
                       set_path: Path | None = None) -> list[Path]:
    """Resume P and T across GQA and TextVQA and return their expected files."""
    paths = output_paths(root, cfg, n_items, out_name, api)
    if all_rows_exist(paths, n_items, api):
        print(f"SKIPPED: all P/T rows already exist for n={n_items} per benchmark under {root / cfg['out_dir'] / out_name}")
        return paths

    print(f"[STAGE] P versus T | R={R} | n={n_items} per benchmark | {n_copies} model copies")
    vlms = api.load_models(cfg, n_copies)
    items = {
        "gqa": api.load_gqa(cfg, "dev", limit=n_items, root=root),
        "textvqa": api.load_textvqa(cfg, "dev", limit=n_items, root=root),
    }
    if set_path is not None:
        set_rows = api.read_set(set_path)["rows"]
        for benchmark, loaded in items.items():
            wanted = [str(row["item_id"]) for row in set_rows if row["benchmark"] == benchmark]
            by_id = {str(item.item_id): item for item in loaded}
            missing = [item_id for item_id in wanted if item_id not in by_id]
            if len(wanted) != n_items or missing:
                raise ValueError(f"set file {set_path} has {len(wanted)} {benchmark} ids; "
                                 f"loader is missing {missing[:3]}")
            items[benchmark] = [by_id[item_id] for item_id in wanted]
    for variant, changes in variant_configs(cfg).items():
        run_cfg = {**cfg, **changes, "res_px": cfg["res_px"]}
        for benchmark, bench_items in items.items():
            path = next(path for path in paths if path.name.startswith(f"{benchmark}_") and f"_{variant}_" in path.name)
            summary = api.run_evaluation(None, bench_items, run_cfg, R, path, resume=True, vlms=vlms, batch_size=BATCH_SIZE)
            print(f"{variant} {benchmark}: n={summary['n']} | accuracy={summary['accuracy']:.1f} | "
                  f"parse={summary['parse_rate']:.1f} | {path}")
    print("PASS thinking batch: P and T rows are complete or resumable")
    return paths
