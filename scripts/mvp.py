"""Thin CLI over adaloop.api. Run from the repo root on the GPU host.

  python scripts/mvp.py smoke
  python scripts/mvp.py splits
  python scripts/mvp.py eval --benchmark gqa --split dev --loops 1 3 5 --limit 20
  python scripts/mvp.py full --shard 0/4        # configs/full_baseline.yaml; shard i of n on full_gpu_groups[i] (GPUs 0-7)
  python scripts/mvp.py grid [--force] --shard 0/2  # S7: configs/mvp.yaml; shard i of n on gpu_groups[i]
  python scripts/mvp.py grid --limit 20         # the grid sample (notebook 03/01): 20 dev items into grid_sample_b8, with an ETA
  python scripts/mvp.py grid --per-split 32     # quick pass into the real grid folder; the full run resumes on it
  python scripts/mvp.py grid-check              # batch 1 against batch 8 on dev items (notebook 03/01)
  python scripts/check_run.py execution_results/mvp/grid_b8 --partial   # check a grid folder (CPU only)
  ADALOOP_SERVER=pace python scripts/mvp.py grid   # placement overlay configs/servers/pace.yaml (one H200)
  python scripts/mvp.py probe-splits            # headroom probe (configs/probe.yaml): manifests; no GPU
  python scripts/mvp.py probe --limit 8         # sample: 8 items per dataset into probe_sample_b8
  python scripts/mvp.py probe --shard 0/1       # the probe into probe_b8, resumable; prints the report when complete
  python scripts/mvp.py probe-report            # the report again, from probe_b8/grid.parquet (CPU)
  python scripts/mvp.py regrade --dir <folder>  # grid_regraded.parquet: ChartQA format-cleaned score beside `correct` (CPU)
  python scripts/mvp.py extra-splits [--grow] [--datasets a,b]   # controller data; optional dev-pool growth, no GPU
  python scripts/mvp.py extra-grid [--datasets a,b] [--limit N | --dev N] [--force] [--tag NAME]   # 15 cells per dataset, resumable
  python scripts/mvp.py upfront --extra [--datasets a,b] [--limit N] [--tag NAME]   # their upfront features
  python scripts/mvp.py cross-gpu-check --tag h200      # the same items on one GPU type, into xgpu_b8_padded_h200
  python scripts/mvp.py cross-gpu-check --compare h200 a100   # agreement per cell (CPU)
  python scripts/mvp.py multiturn --limit 2     # multi-turn GQA (configs/multiturn.yaml): 2 conversations, sample folder
  python scripts/mvp.py multiturn               # all conversations into multiturn_b8[_padded], resumable
  python scripts/mvp.py multiturn-report        # accuracy / FLOPs / KV per turn from the saved rows (CPU)
  python scripts/mvp.py multiimage [--limit N]  # multi-image probe (configs/multiimage.yaml), batch 1, resumable
  python scripts/mvp.py multiimage --config configs/multiimage_cauldron.yaml [--datasets a,b]   # Cauldron sets
  python scripts/mvp.py agentic --task androidcontrol|vstar [--limit N] [--ks 1.0]   # offline agentic tasks, resumable
  python scripts/mvp.py loop-inspect [--grid PATH] [--limit N] [--all-layers]   # nb13: per-pass states of a few items
  python scripts/mvp.py judge --dir execution_results/mvp/<folder>   # label ungraded (open-ended) rows, fill grid*.parquet
  python scripts/mvp.py judge-validate          # judge against exact-match grades on 256 saved GQA / TextVQA rows
  python scripts/mvp.py pareto --limit 32       # nb07 step 7 (S5b); without --limit the full sweep, resuming
  python scripts/mvp.py upfront                 # S13: upfront features of the grid items (no decoder pass), one copy
  python scripts/mvp.py teacher --shard 0/4     # S8: configs/train_lora.yaml (GPUs 0-7), one process per shard
  python scripts/mvp.py train --variant A       # S9: full LoRA run, configs/train_lora.yaml (a free pair of 0-7)
  python scripts/mvp.py train --variant B --smoke   # S9 smoke run (pairs of smoke.gpu_groups); A and B may run at once

`smoke` and `eval` replace Jiaqi-Gao/adaloop-vlm:scripts/{smoke_test,run_grid}.py @ e870bff.
`smoke`, `eval`, `upfront`, `grid-check` and `pareto` pick a free GPU group; `splits` needs no GPU.
The group is selected before `adaloop.api` is imported (that import initializes CUDA).
`train` claims its GPU pair with a lock, so two runs started together get different pairs.
`grid-merge [--dir <folder>]` writes grid.parquet from the rows a run folder holds so far (CPU, no weights).
`full`, `grid`, `grid-check`, `probe`, `pareto`, `upfront`, `teacher` and `train` are resumable: rerun the same command after an interruption.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpus import claim_gpu_group, select_gpu_group, select_idle_gpu  # noqa: E402
from utils.io import load_config  # noqa: E402

BENCHMARKS = ["gqa", "textvqa"]


def cmd_smoke(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Load the model and answer one dev item at R=3."""
    vlm = api.load_model(cfg)
    item = api.load_gqa(cfg, "dev", limit=1, root=ROOT)[0]
    row = api.evaluate_item(vlm, item, cfg, R=3)
    print(json.dumps({k: row[k] for k in ("question_type", "pred", "answers", "correct", "n_vis", "generate_s")}))


def cmd_splits(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Create (or check; --grow: extend to the configured sizes) the split manifests and print their sizes."""
    for benchmark, build in (("gqa", api.build_gqa_splits), ("textvqa", api.build_textvqa_splits)):
        manifest = build(cfg, ROOT, grow=args.grow)
        print(benchmark, {name: len(ids) for name, ids in manifest["splits"].items()}, "hash", manifest["hash"])


def cmd_eval(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Evaluate one benchmark split at each requested R (full tokens), resumable."""
    if args.split == "test":
        raise SystemExit("the test split is frozen until stage S12")
    load_items = {"gqa": api.load_gqa, "textvqa": api.load_textvqa}[args.benchmark]
    items = load_items(cfg, args.split, limit=args.limit, root=ROOT)
    vlm = api.load_model(cfg)
    out_dir = ROOT / cfg["out_dir"] / "eval"
    for R in args.loops:
        out = out_dir / f"{args.benchmark}_{args.split}_n{len(items)}_res{cfg['res_px']}_R{R}_{api.config_hash(cfg)}.jsonl"
        summary = api.run_evaluation(vlm, items, cfg, R, out, resume=True)
        print(json.dumps(summary))


def parse_shard(text: str, groups: list[list[int]]) -> tuple[int, int]:
    """Parse `i/n` (i is 0-based); refuse shards that do not fit the command's GPU groups."""
    try:
        i_text, n_text = text.split("/")
        i, n = int(i_text), int(n_text)
    except ValueError:
        raise SystemExit(f"--shard must look like 0/2, got {text!r}")
    n_groups = len(groups)
    if not 1 <= n <= n_groups:
        raise SystemExit(f"--shard {text}: n must be between 1 and {n_groups} (number of GPU groups)")
    if not 0 <= i < n:
        raise SystemExit(f"--shard {text}: i must be between 0 and {n - 1}")
    return i, n


def cmd_full(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Run shard i of n of the full baseline on GPU group i, resumable."""
    vlm = api.load_model(cfg)
    api.run_full(vlm, cfg, ROOT, shard=args.shard)


def sample_items(api: ModuleType, cfg: dict, limit: int) -> list:
    """The first `limit` dev items, half GQA (the larger half) and half TextVQA, as in nb08's sample."""
    picked = []
    for load, n in ((api.load_gqa, limit - limit // 2), (api.load_textvqa, limit // 2)):
        if n:
            picked += load(cfg, "dev", limit=n, root=ROOT)
    return picked


def quick_items(api: ModuleType, vlm, items: list, cfg: dict, per_split: int) -> list:
    """The first `per_split` items of each benchmark x split, widened to the whole batches of the full run that hold
    them, so the full run later skips those batches and every item is run once."""
    count, first = {}, set()
    for item in items:
        group = (item.benchmark, item.split)
        count[group] = count.get(group, 0) + 1
        if count[group] <= per_split:
            first.add((item.benchmark, item.item_id))
    chunks = api.item_chunks(vlm, items, cfg, cfg["grid_batch"]["size"])
    wide = [item for chunk in chunks if any((i.benchmark, i.item_id) in first for i in chunk) for item in chunk]
    print(f"quick pass: first {per_split} items of {len(count)} benchmark x split groups = {len(first)} items, "
          f"{len(wide)} with their whole batches")
    return wide


def cmd_grid(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Run shard i of n of the grid and of its noise re-run, then merge; resumable.

    --limit writes only the sample items, into the sample folder. --per-split writes the first items of each
    benchmark x split into the real grid folder; the full run continues on top of them. grid.parquet is written only
    when every expected row is there, grid_partial.parquet always (except --limit, which mirrors nb08).
    """
    if any(n is not None and n < 1 for n in (args.limit, args.per_split)):
        raise SystemExit("--limit and --per-split must be at least 1")
    if args.limit is not None and args.per_split is not None:
        raise SystemExit("use --limit or --per-split, not both")
    cfg = api.grid_config(cfg)
    items = api.grid_items(cfg, ROOT)
    full_again = api.noise_items(items, cfg)
    full_dir = api.grid_dir(cfg, ROOT)  # grid batch size in the name, the same folder as nb08
    if args.limit is None and args.per_split is None and not args.force and api.saved_grid_complete(cfg, ROOT, items, full_again):
        print("SKIPPED grid: pulled grid_main has every requested main and noise re-run cell for this config")
        return
    vlm = api.load_model(cfg)
    only, again, out_dir = items, full_again, full_dir
    if args.limit is not None:
        only = sample_items(api, cfg, args.limit)
        again = api.rerun_items(only, 2, cfg["splits"]["seed"])
        out_dir = api.grid_dir(cfg, ROOT, "grid_sample")
    elif args.per_split is not None:
        only = quick_items(api, vlm, items, cfg, args.per_split)
        keys = {(item.benchmark, item.item_id) for item in only}
        again = [item for item in full_again if (item.benchmark, item.item_id) in keys]  # part of the full re-run
    n_cells = len(cfg["k_grid"]) * len(cfg["R_grid"])
    before = api.count_done(out_dir, cfg)

    ### Step-1:- Main run and noise re-run
    start = time.perf_counter()
    # meta.json names what the folder should end up with: a quick pass fills the real grid folder, so the full lists
    target, target_again = (only, again) if args.limit is not None else (items, full_again)
    launch = {"command": "grid", "shard": list(args.shard), "limit": args.limit, "per_split": args.per_split}
    with api.record_launch(out_dir, cfg, ROOT, target, target_again, launch):
        main_n, main_s = api.run_grid([vlm], items, cfg, out_dir, shard=args.shard, only=only)
        again_n, again_s = 0, 0.0
        if again:
            # the re-run's batches come from the whole noise selection, also when --per-split writes only part of it
            again_n, again_s = api.run_grid([vlm], items, cfg, out_dir, shard=args.shard, rerun_id=1, only=again,
                                            rerun_set=target_again)
        else:
            print("noise re-run skipped: none of these items is in the full re-run set")
    wall = time.perf_counter() - start
    generated, seconds = main_n + again_n, main_s + again_s
    per_answer = seconds / generated if generated else None
    print(f"this launch: {generated} answers generated, {api.count_done(out_dir, cfg) - before} rows written | "
          f"wall {wall:.1f} s, batches {seconds:.1f} s"
          + (f" | {per_answer:.3f} s per answer" if generated else ""))

    ### Step-2:- Merge and count (shard runs: the counts are complete once every shard has finished)
    if not any(out_dir.glob(f"grid_*_{api.config_hash(cfg)}.jsonl")):
        print(f"no result files yet in {out_dir}")
        return
    params = api.cost_params(vlm.model)
    name = "grid.parquet" if args.limit is not None else "grid_partial.parquet"
    table = api.merge_grid(out_dir, cfg, name=name, params=params)
    expected = {0: len(only) * n_cells, 1: len(again) * n_cells}
    got = table.rerun_id.value_counts().to_dict()
    for rerun_id, n in expected.items():
        print(f"rerun_id={rerun_id}: {got.get(rerun_id, 0)} rows (this run's items: {n})")
    if args.limit is None and args.per_split is None and all(got.get(r, 0) == n for r, n in expected.items()):
        name = "grid.parquet"
        api.merge_grid(out_dir, cfg, name=name, params=params)
    print(f"merged {len(table)} rows -> {out_dir / name}")
    if args.per_split is not None:
        main = table[table.rerun_id == 0]
        accuracy = main.groupby(["benchmark", "split", "k", "R"]).correct.agg(["size", "mean"]).reset_index()
        accuracy["mean"] = (100 * accuracy["mean"]).round(1)
        print(accuracy.rename(columns={"size": "n", "mean": "accuracy"}).to_string(index=False))

    ### Step-3:- How long the rest of the full run takes at this speed (counts unwritten batch neighbours too)
    left = (api.grid_remaining(vlm, items, cfg, full_dir)
            + api.grid_remaining(vlm, items, cfg, full_dir, rerun_id=1, only=full_again))
    eta = "unknown (nothing was generated in this launch)" if per_answer is None else \
        f"{left * per_answer / 3600:.2f} h on one model copy"
    print(f"full run: {left} answers left to generate | ETA {eta}")


def cmd_grid_check(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Batch 1 against the grid batch on dev items (nb08 Step-2b, same folders and csv); resumable."""
    cfg = api.grid_config(cfg)
    check, size = cfg["grid_batch"]["check"], cfg["grid_batch"]["size"]
    check_cfg = {**cfg, "k_grid": check["ks"], "R_grid": [check["R"]]}
    items = api.grid_items(cfg, ROOT)
    check_items = [item for load in (api.load_gqa, api.load_textvqa)
                   for item in load(cfg, "dev", limit=check["n_items"], root=ROOT)]
    vlm = api.load_model(cfg)
    out_dir = api.grid_dir(cfg, ROOT)
    check_dir = out_dir / f"b1_vs_b{size}"
    regimes, generated, seconds = {}, 0, 0.0
    start = time.perf_counter()
    for batch in (1, size):
        print(f"[STAGE] {len(check_items)} dev items at batch {batch}")
        launch = {"command": "grid-check", "batch_size": batch}
        with api.record_launch(check_dir / f"b{batch}", check_cfg, ROOT, check_items, [], launch):
            n, s = api.run_grid([vlm], items, check_cfg, check_dir / f"b{batch}", batch_size=batch, only=check_items)
        generated, seconds = generated + n, seconds + s
        regimes[batch] = api.merge_grid(check_dir / f"b{batch}", check_cfg)
    print(f"this launch: {generated} answers generated | wall {time.perf_counter() - start:.1f} s, "
          f"batches {seconds:.1f} s" + (f" | {seconds / generated:.3f} s per answer" if generated else ""))
    for batch, table in regimes.items():
        expected = len(check_items) * len(check["ks"])
        print(f"batch {batch}: {len(table)} rows of {expected} expected")
        if len(table) != expected:
            raise SystemExit(f"batch {batch} is incomplete: rerun the same command")
    regime_table = api.batch_regime_table(regimes[1], regimes[size], check["n_boot"], cfg["splits"]["seed"])
    csv = out_dir / f"b1_vs_b{size}.csv"
    regime_table.to_csv(csv, index=False)
    print(regime_table.round(2).to_string(index=False))
    print(f"saved {csv}")


def cmd_probe_splits(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Create (or check) the manifests of the probe datasets, leaving out images close to a GQA / TextVQA image."""
    extra = cfg["extra_benchmarks"]
    dedupe = api.load_config(ROOT / extra["dedupe_config"])["dedupe"]
    hashes = api.all_eval_hashes(cfg, ROOT / cfg["out_dir"] / extra["hash_cache"])
    print(f"{len(hashes)} GQA + TextVQA images hashed | distances {dedupe}")
    for name in extra["sets"]:
        manifest = api.build_extra_splits(cfg, name, hashes, dedupe, ROOT)
        print(name, {split: len(ids) for split, ids in manifest["splits"].items()},
              f"| {len(manifest['dropped_near_eval'])} images left out | hash {manifest['hash']}")


def print_probe_report(api: ModuleType, table, cfg: dict, out_dir: Path) -> None:
    """Print the per-dataset probe report and save it next to the rows."""
    report = api.probe_report(table, cfg)
    report.to_csv(out_dir / "probe_report.csv", index=False)
    print(report.set_index("benchmark").T.to_string(float_format=lambda v: f"{v:.1f}"))
    print(f"saved {out_dir / 'probe_report.csv'}")


def cmd_probe(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Run the probe cells on the extra datasets under the grid's config, then merge; resumable.

    --limit writes only the first N items of each dataset, into the sample folder.
    """
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    cfg = api.grid_config(cfg)  # the grid's answer cap, so also its config hash
    extra = cfg["extra_benchmarks"]
    ks, Rs = extra["ks"], extra["Rs"]
    items = api.probe_items(cfg, ROOT)  # all of them define the batches, also under --limit
    again = api.probe_rerun_items(items, cfg)
    only, out_dir = items, api.grid_dir(cfg, ROOT, "probe")
    if args.limit is not None:
        only = [item for name in extra["sets"] for item in [i for i in items if i.benchmark == name][: args.limit]]
        again = list({item.benchmark: item for item in only}.values())  # one re-run item per dataset
        out_dir = api.grid_dir(cfg, ROOT, "probe_sample")
    n_cells = len(ks) * len(Rs)
    print(f"config {api.config_hash(cfg)} | {len(only)} items + {len(again)} re-run x {n_cells} cells "
          f"= {(len(only) + len(again)) * n_cells} rows | {out_dir}")
    vlm = api.load_model(cfg)

    ### Step-1:- Main run and noise re-run
    start = time.perf_counter()
    launch = {"command": "probe", "shard": list(args.shard), "limit": args.limit}
    with api.record_launch(out_dir, cfg, ROOT, only, again, launch, ks=ks, Rs=Rs):
        main_n, main_s = api.run_grid([vlm], items, cfg, out_dir, shard=args.shard, only=only, ks=ks, Rs=Rs)
        again_n, again_s = api.run_grid([vlm], items, cfg, out_dir, shard=args.shard, rerun_id=1, only=again,
                                        ks=ks, Rs=Rs)
    generated, seconds = main_n + again_n, main_s + again_s
    print(f"this launch: {generated} answers generated | wall {time.perf_counter() - start:.1f} s"
          + (f" | {seconds / generated:.3f} s per answer" if generated else ""))

    ### Step-2:- Merge; the report once every row is there
    if not any(out_dir.glob(f"grid_*_{api.config_hash(cfg)}.jsonl")):
        print(f"no result files yet in {out_dir}")
        return
    params = api.cost_params(vlm.model)
    table = api.merge_grid(out_dir, cfg, name="grid_partial.parquet", params=params)
    expected = (len(only) + len(again)) * n_cells
    print(f"{len(table)} of {expected} rows")
    if len(table) == expected:
        table = api.merge_grid(out_dir, cfg, params=params)
        print_probe_report(api, table, cfg, out_dir)


def cmd_probe_report(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """The probe report from the merged table of a finished run (no GPU)."""
    out_dir = api.grid_dir(api.grid_config(cfg), ROOT, "probe")
    print_probe_report(api, api.load_grid(out_dir / "grid.parquet", include_reruns=True), cfg, out_dir)


def extra_names(cfg: dict, args: argparse.Namespace) -> list[str]:
    """The datasets of --datasets (default: all of `extra_benchmarks.sets`)."""
    sets = cfg["extra_benchmarks"]["sets"]
    names = [n for n in args.datasets.split(",") if n] if args.datasets else list(sets)
    unknown = [n for n in names if n not in sets]
    if unknown:
        raise SystemExit(f"unknown datasets {unknown}; known: {list(sets)}")
    return names


def built_names(cfg: dict, names: list[str]) -> list[str]:
    """`names` without the Cauldron sets that have no manifest (extra-splits skipped them or was not run)."""
    sets = cfg["extra_benchmarks"]["sets"]
    missing = [n for n in names if "cauldron" in sets[n] and not (ROOT / sets[n]["manifest"]).exists()]
    if missing:
        print(f"SKIPPED, no split manifest: {missing}")
    return [n for n in names if n not in missing]


def cmd_extra_splits(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Download, filter and split the controller-training datasets; check that every item loads."""
    extra = cfg["extra_benchmarks"]
    dedupe = api.load_config(ROOT / extra["dedupe_config"])["dedupe"]
    hashes = api.all_eval_hashes(cfg, ROOT / cfg["out_dir"] / extra["hash_cache"])
    print(f"{len(hashes)} GQA + TextVQA images hashed | distances {dedupe}")
    names = extra_names(cfg, args)
    cauldron = any("cauldron" in extra["sets"][name] for name in names)
    missing = extra.get("post_store_missing", "error")
    post = api.post_store_hashes(ROOT / extra["post_store"], missing) if cauldron else None
    for name in names:
        should_grow = args.grow and name in extra.get("grow_dev", {})
        manifest = api.build_extra_train_splits(cfg, name, hashes, dedupe, ROOT, post_hashes=post,
                                                grow=should_grow)
        if manifest is None:  # too few items left: said by the builder
            continue
        graders = {}
        for item in api.load_extra_train(cfg, name, root=ROOT):
            graders[item.meta["grader"]] = graders.get(item.meta["grader"], 0) + 1
        print(f"{name} | source split {manifest['source_split']} | "
              f"{ {split: len(ids) for split, ids in manifest['splits'].items()} } | graders {graders} | "
              f"{len(manifest['dropped_near_eval'])} images near eval, {manifest['n_dropped_tall_images']} too tall | "
              f"hash {manifest['hash']}")


def cmd_grid_merge(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """grid.parquet from whatever rows a run folder holds (--dir; default: the grid folder), finished or not. CPU only."""
    cfg = api.grid_config(cfg)
    folder = ROOT / args.dir if args.dir else api.grid_dir(cfg, ROOT)
    params = api.cost_params_from_config(cfg["model_id"])  # config only, no weights
    table = api.merge_grid(folder, cfg, params=params)
    for rerun_id, name in ((0, "main"), (1, "re-run")):
        rows = table[table.rerun_id == rerun_id]
        print(f"{name}: {len(rows)} rows, {len(rows[['benchmark', 'item_id']].drop_duplicates())} items")
    if not (table.rerun_id == 1).any():
        print("noise pending: no re-run rows yet")
    print(f"merged {len(table)} rows -> {folder / 'grid.parquet'} (completeness: scripts/check_run.py)")


def cmd_regrade(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """grid_regraded.parquet next to --dir's rows: `correct` unchanged, new `correct_clean`. CPU only."""
    if not args.dir:
        raise SystemExit("regrade needs --dir, a run folder with grid.parquet or grid_partial.parquet")
    import pandas as pd

    folder = ROOT / args.dir
    found = [folder / name for name in ("grid.parquet", "grid_partial.parquet") if (folder / name).exists()]
    if not found:
        raise SystemExit(f"no grid.parquet or grid_partial.parquet in {folder}")
    table = api.add_correct_clean(pd.read_parquet(found[0]))
    table.to_parquet(folder / "grid_regraded.parquet", index=False)
    main_run = table[table.rerun_id == 0]
    print(main_run.groupby(["benchmark", "k", "R"])[["correct", "correct_clean"]].mean().round(4).to_string())
    print(f"{len(table)} rows of {found[0].name} -> {folder / 'grid_regraded.parquet'}")


def merge_folder(api: ModuleType, vlm, cfg: dict, folder: Path, n_rows: int | None) -> None:
    """grid_partial.parquet always, grid.parquet once all `n_rows` rows are there (None: a part run, never)."""
    params = api.cost_params(vlm.model)
    table = api.merge_grid(folder, cfg, name="grid_partial.parquet", params=params)
    if len(table) == n_rows:
        api.merge_grid(folder, cfg, params=params)
    print(f"{len(table)} of {n_rows} rows -> {folder}")


def cmd_extra_grid(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """All grid cells on the controller-training datasets, one folder per dataset; resumable.

    --limit writes only the first N items of each dataset, into the extra_sample folders.
    --dev writes the first N dev items of each dataset first, into the normal folders: normal rows of the batches the
    full run cuts, so it skips them later. No re-run.
    """
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    if args.dev is not None and (args.dev < 1 or args.limit is not None):
        raise SystemExit("--dev must be at least 1 and cannot be combined with --limit")
    cfg = api.grid_config(cfg)  # the grid's answer cap, so also its config hash
    names = extra_names(cfg, args)
    base = api.extra_dir(cfg, ROOT, "extra" if args.limit is None else "extra_sample", args.tag)
    n_cells = len(cfg["k_grid"]) * len(cfg["R_grid"])
    print(f"config {api.config_hash(cfg)} | {names} x {n_cells} cells | {base}")
    vlm = None
    for name in built_names(cfg, names):
        items = api.load_extra_train(cfg, name, root=ROOT)  # all of them define the batches, also under --limit
        if args.dev is not None:
            only, again = [item for item in items if item.split == "dev"][: args.dev], []
        else:
            only = items if args.limit is None else items[: args.limit]
            again = api.extra_rerun_items(items, cfg) if args.limit is None else only[:1]
        if args.limit is None and not args.force and api.saved_extra_grid_complete(cfg, ROOT, name, only):
            print(f"SKIPPED {name}: pulled grid_extra has every requested dev item-cell for this config")
            continue
        folder = base / name
        launch = {"command": "extra-grid", "dataset": name, "limit": args.limit, "dev": args.dev}
        print(f"[STAGE] {name}: {len(only)} items + {len(again)} re-run")
        if vlm is None:
            vlm = api.load_model(cfg)
        generated, seconds = api.run_folder(vlm, items, only, again, cfg, ROOT, folder, launch, dataset=name)
        print(f"{name}: {generated} answers generated"
              + (f" | {seconds / generated:.3f} s per answer" if generated else ""))
        merge_folder(api, vlm, cfg, folder, None if args.dev is not None else (len(only) + len(again)) * n_cells)


def cmd_cross_gpu_check(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """--tag: run the check items on this GPU type. --compare A B: agreement of two finished runs (no GPU)."""
    cfg = api.grid_config(cfg)
    if args.compare:
        a, b = (api.extra_dir(cfg, ROOT, "xgpu", tag) for tag in args.compare)
        table = api.compare_gpu_runs(a, b)
        csv = a.parent / f"xgpu_{args.compare[0]}_vs_{args.compare[1]}.csv"
        table.to_csv(csv, index=False)
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"saved {csv}")
        return
    if not args.tag:
        raise SystemExit("cross-gpu-check needs --tag NAME (run) or --compare A B")
    items = api.cross_gpu_items(cfg, ROOT)[: args.limit]
    folder = api.extra_dir(cfg, ROOT, "xgpu", args.tag)
    vlm = api.load_model(cfg)
    launch = {"command": "cross-gpu-check", "tag": args.tag, "limit": args.limit}
    generated, _ = api.run_folder(vlm, items, items, [], cfg, ROOT, folder, launch)
    print(f"{generated} answers generated")
    merge_folder(api, vlm, cfg, folder, len(items) * len(cfg["k_grid"]) * len(cfg["R_grid"]))


def print_multiturn_report(api: ModuleType, cfg: dict, out_dir: Path) -> None:
    """Print the multi-turn tables and save them next to the rows."""
    for table in api.multiturn_report(out_dir, cfg):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"saved {out_dir / 'multiturn_accuracy.csv'} and {out_dir / 'multiturn_cost.csv'}")


def cmd_multiturn(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Run conversations and their single-turn control over the multi-turn cells, resumable.

    --limit runs the first N conversations into the sample folder. The first call also writes the manifest.
    """
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    cfg = api.grid_config(cfg)  # the grid's answer cap, so also its config hash
    conversations = api.load_multiturn(cfg, ROOT, limit=args.limit)
    out_dir = api.grid_dir(cfg, ROOT, "multiturn" if args.limit is None else "multiturn_sample")
    settings = cfg["multiturn"]
    n_answers = sum(map(len, conversations)) * len(settings["ks"]) * len(settings["Rs"]) * 2
    print(f"config {api.config_hash(cfg)} | {len(conversations)} conversations, {n_answers} answers | {out_dir}")
    vlm = api.load_model(cfg)
    start = time.perf_counter()
    generated = api.run_multiturn(vlm, conversations, cfg, ROOT, out_dir, {"command": "multiturn", "limit": args.limit})
    wall = time.perf_counter() - start
    print(f"this launch: {generated} answers generated | wall {wall:.1f} s"
          + (f" | {wall / generated:.3f} s per answer" if generated else ""))
    print_multiturn_report(api, cfg, out_dir)


def cmd_multiturn_report(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """The multi-turn report of the full run folder (no GPU)."""
    cfg = api.grid_config(cfg)
    print_multiturn_report(api, cfg, api.grid_dir(cfg, ROOT, "multiturn"))


def cmd_multiimage(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """All grid cells on the multi-image probe items, batch 1, resumable. --limit: first N items, sample folder.

    A config with `multiimage.sets` (configs/multiimage_cauldron.yaml) runs each of them (--datasets) into its own
    folder, keeping items apart from the post-training store's images too.
    """
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    cfg = api.grid_config(cfg)  # the grid's answer cap, so also its config hash
    settings = cfg["multiimage"]
    dedupe = api.load_config(ROOT / settings["dedupe_config"])["dedupe"]
    hashes = api.all_eval_hashes(cfg, ROOT / cfg["out_dir"] / settings["hash_cache"])
    base = "multiimage_b1" if args.limit is None else "multiimage_sample_b1"
    if "sets" not in settings:
        runs = [(cfg, base)]
    else:
        names = [n for n in args.datasets.split(",") if n] if args.datasets else list(settings["sets"])
        unknown = [n for n in names if n not in settings["sets"]]
        if unknown:
            raise SystemExit(f"unknown datasets {unknown}; known: {list(settings['sets'])}")
        post = api.post_store_hashes(ROOT / settings["post_store"], settings.get("post_store_missing", "error"))
        hashes += post
        s8_check = "done" if post else "pending"
        common = {**{key: value for key, value in settings.items() if key != "sets"}, "s8_check": s8_check}
        runs = [({**cfg, "multiimage": {**common, **settings["sets"][n]}}, f"{base}_{n}") for n in names]
    vlm = None
    for run_cfg, folder in runs:
        items = api.load_multiimage(run_cfg, hashes, dedupe)[: args.limit]
        out_dir = ROOT / cfg["out_dir"] / folder
        n_answers = len(items) * len(cfg["k_grid"]) * len(cfg["R_grid"])
        print(f"config {api.config_hash(cfg)} | {len(items)} items, {n_answers} answers | {out_dir}")
        vlm = vlm or api.load_model(cfg)
        start = time.perf_counter()
        generated = api.run_multiimage(vlm, items, run_cfg, out_dir)
        wall = time.perf_counter() - start
        print(f"this launch: {generated} answers generated | wall {wall:.1f} s"
              + (f" | {wall / generated:.3f} s per answer" if generated else ""))
        print(api.multiimage_table(out_dir, run_cfg).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


def cmd_agentic(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Offline agentic task (--task) at k_grid (or --ks) x R_grid, batch 1, resumable. --limit: first N, sample folder."""
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    if args.ks:
        cfg = {**cfg, "k_grid": args.ks}  # not part of the agentic hash: more cells later resume the same file
    settings = cfg["agentic"]
    dedupe = api.load_config(ROOT / settings["dedupe_config"])["dedupe"]
    hashes = api.all_eval_hashes(cfg, ROOT / cfg["out_dir"] / settings["hash_cache"])
    if args.task == "androidcontrol":
        units = [api.android_calls(e, cfg) for e in api.load_androidcontrol(cfg, hashes, dedupe, args.limit)]
    else:
        units = [api.vstar_calls(item, cfg) for item in api.load_vstar(cfg, hashes, dedupe, args.limit)]
    out_dir = ROOT / cfg["out_dir"] / f"agentic_{args.task}{'' if args.limit is None else '_sample'}"
    total = api.n_answers(units, cfg)
    print(f"config {api.agentic_hash(cfg)} | {len(units)} units, {total} answers (about {total * 0.6 / 60:.0f} min "
          f"at 0.6 s each) | {out_dir}")
    vlm = api.load_model(cfg)
    start = time.perf_counter()
    generated = api.run_agentic(vlm, units, cfg, out_dir)
    wall = time.perf_counter() - start
    print(f"this launch: {generated} answers generated | wall {wall:.1f} s"
          + (f" | {wall / generated:.3f} s per answer" if generated else ""))
    print(api.agentic_table(out_dir, cfg).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


def cmd_loop_inspect(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Capture the per-pass states, attention and readout of a few items (nb13). --limit: first N of each list."""
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    cfg = api.grid_config(cfg)  # the grid's answer cap, so also its config hash
    settings = api.load_config(ROOT / "configs" / "loop_inspect.yaml")
    records = api.loop_items(settings, cfg, ROOT, args.grid)
    name = settings["out"]
    if args.limit is not None:
        records = {kind: rows[: args.limit] for kind, rows in records.items()}
        name += "_sample"
    out_dir = ROOT / cfg["out_dir"] / name
    print(f"config {api.config_hash(cfg)} | {len(records['inspect'])} inspection + {len(records['summary'])} summary "
          f"items, 5 answers each | {out_dir}")
    for r in records["inspect"]:
        print(f"  inspect {r['benchmark']} {r['split']} {r['item_id']} | correct at R=1..5: {r['pattern']}")
    vlm = api.load_model(cfg)
    api.run_loop_inspect(vlm, records, cfg, settings, ROOT, out_dir, all_layers=args.all_layers or None)
    size = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    print(f"saved {out_dir} ({size / 1024**2:.1f} MiB)")


def cmd_pareto(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """The S5b Pareto sweep of nb07 step 7 (--limit: first N dev items per benchmark), resumable.

    Answers are capped at `pareto.max_new_tokens`, so the rows have other config hashes than nb07's and sit next to
    them in the same folders. Accuracy rows are generated in batches of `eval_batch_size`; the latency pass is batch 1.
    """
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    import pandas as pd

    cfg = {**cfg, "max_new_tokens": cfg["pareto"]["max_new_tokens"]}
    n_full = cfg["pareto"]["n_items"]
    full_items = {"gqa": api.load_gqa(cfg, "dev", limit=n_full, root=ROOT),
                  "textvqa": api.load_textvqa(cfg, "dev", limit=n_full, root=ROOT)}
    n = args.limit or n_full
    items = {benchmark: bench_items[:n] for benchmark, bench_items in full_items.items()}
    if args.only:  # one process per benchmark: the result files are per (benchmark, cell), so two may run at once
        full_items, items = {args.only: full_items[args.only]}, {args.only: items[args.only]}
    base = ROOT / cfg["out_dir"]
    out_dir, latency_dir = base / "nb07" / "pareto", base / "nb07" / "pareto_latency"
    reuse, reuse_latency = base / cfg["pareto"]["reuse_dir"], base / cfg["pareto"]["reuse_latency_dir"]

    def count(run_items: dict, folder: Path, done_dir: Path) -> tuple[int, int]:
        """(rows of the sweep, rows still missing)."""
        status = api.pareto_status(run_items, cfg, folder, done_dir)
        return sum(row["n_items"] for row in status), sum(row["missing"] for row in status)

    total, left = count(items, out_dir, reuse)
    batch = cfg["eval_batch_size"]
    print(f"accuracy rows: total {total} | done {total - left} | left {left} | batch {batch} | {out_dir}")
    latency_items = {benchmark: bench_items[: cfg["latency_items"]] for benchmark, bench_items in items.items()}
    if not args.skip_latency:
        lat_total, lat_left = count(latency_items, latency_dir, reuse_latency)
        print(f"latency rows: total {lat_total} | done {lat_total - lat_left} | left {lat_left} | batch 1")
    vlm = api.load_model(cfg)

    ### Step-1:- Accuracy rows
    start = time.perf_counter()
    rows = api.run_pareto([vlm], items, cfg, out_dir, reuse, batch_size=batch)
    wall = time.perf_counter() - start
    per_answer = wall / left if left else None
    full_left = count(full_items, out_dir, reuse)[1]
    if per_answer is None:
        print(f"nothing to generate | full sweep ({n_full} per benchmark): {full_left} answers left")
    else:
        print(f"{left} answers in {wall:.0f} s: {per_answer:.3f} s per answer | full sweep ({n_full} per benchmark): "
              f"{full_left} answers left, ETA {full_left * per_answer / 3600:.2f} h (latency pass not included)")

    ### Step-2:- Latency pass (batch 1), then the table
    latency_rows = [] if args.skip_latency else api.run_pareto([vlm], latency_items, cfg, latency_dir, reuse_latency)
    table = api.pareto_table(rows, latency_rows, cfg)
    csv = base / "nb07" / f"pareto_cli_n{n}{'_' + args.only if args.only else ''}.csv"
    pd.DataFrame(table).to_csv(csv, index=False)
    for line in table:
        if line["benchmark"] == "all":
            print(f"{line['cell']:18s} accuracy {line['accuracy']:5.1f} | kept {line['n_vis']:6.1f} | "
                  f"{line['gflops_total']:8.2f} GFLOPs | parsed {line['parse_rate']:.0f}%")
    print(f"saved {csv}")


def cmd_upfront(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Save the upfront features of the grid items (--limit: only the first ones) next to the grid, resumable.

    --extra: of the controller-training datasets instead (--datasets, --tag as extra-grid), each into the `upfront`
    folder of its extra grid folder.
    """
    cfg = api.grid_config(cfg)  # the features carry the grid's config hash
    if args.extra:
        names, base = extra_names(cfg, args), api.extra_dir(cfg, ROOT, "extra", args.tag)
        vlm = api.load_model(cfg)
        for name in built_names(cfg, names):
            items = api.load_extra_train(cfg, name, root=ROOT)[: args.limit]
            written = api.run_upfront(vlm, items, cfg, base / name / "upfront")
            print(f"{name}: {written} new of {len(items)} items | {base / name / 'upfront'}")
        return
    items = api.grid_items(cfg, ROOT)[: args.limit]
    folder = api.upfront_dir(cfg, ROOT)
    written = api.run_upfront(api.load_model(cfg), items, cfg, folder)
    print(f"{written} new of {len(items)} items | {folder}")


def cmd_teacher(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Build shard i of n of the teacher cache on GPU group i, resumable."""
    vlm = api.load_model(cfg)
    items = api.teacher_items(cfg, ROOT, limit=args.limit, shard=args.shard)
    done = api.build_teacher_cache([vlm], items, cfg, ROOT, shard=args.shard)
    print(f"{done['new_records']} new records in {done['seconds']:.0f} s | {done['folder']}")


def cmd_train(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Train the LoRA of one variant on lora_train against the S8 cache (full, or the smoke settings); resumable."""
    api.require_compressor(cfg)  # before the data and the model are loaded
    vcfg = api.variant_config(cfg, args.variant)
    smoke = cfg["smoke"]
    name, limit, steps, eff_batch = "full", None, None, None  # None: cfg["train"]
    if args.smoke:
        name, limit, steps, eff_batch = "smoke", smoke["n_per_benchmark"], smoke["steps"], smoke["eff_batch"]
    items = api.teacher_items(vcfg, ROOT, limit=limit, lazy=True)
    targets = api.load_targets(items, vcfg, ROOT)
    vlm = api.load_model(vcfg)
    peft_model = api.attach_lora(vlm, vcfg)
    run_dir = api.lora_run_dir(vcfg, ROOT, name)
    history = api.train_lora(vlm, peft_model, items, targets, vcfg, run_dir, steps=steps, eff_batch=eff_batch)
    print(f"{len(history)} steps done | {run_dir}")
    if args.smoke:
        print(api.lora_run_estimate(history, vcfg, eff_batch))


def cmd_judge(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Judge the ungraded rows of a results folder (resumable), then fill its merged tables."""
    if args.dir is None:
        raise SystemExit("judge needs --dir <results folder>")
    folder = ROOT / args.dir  # an absolute --dir stays as it is
    api.judge_folder(folder, cfg, ROOT)
    counts = api.merge_judge(folder, cfg)
    for name, (filled, left) in counts.items():
        print(f"{name}: {filled} rows filled, {left} still without a grade")
    if not counts:
        print(f"no grid*.parquet in {folder}: labels are saved; merge the rows, then run this again")


def cmd_judge_validate(api: ModuleType, cfg: dict, args: argparse.Namespace) -> None:
    """Agreement of the judge with the exact-match grades on a balanced sample of saved rows."""
    settings = cfg["judge"]["validate"]
    agreement, confusion, shown, _ = api.validate_judge(cfg, ROOT)
    for line in shown.to_dict("records"):
        print(f"[{line['benchmark']} {line['item_id']}] exact {line['exact']} judge {line['judge']} | "
              f"Q: {line['question']} | gold: {line['gold']} | pred: {line['pred']}")
    print(agreement.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(confusion.to_string(index=False))
    overall = agreement.set_index("benchmark").loc["all", "agreement"]
    verdict = "meets" if overall >= settings["target_agreement"] else "is BELOW"
    print(f"agreement {overall:.1f}% {verdict} the target of {settings['target_agreement']}%")
    print(f"saved {ROOT / cfg['out_dir'] / settings['out']}")


def select_gpus(cfg: dict, args: argparse.Namespace) -> None:
    """Pick the GPU group for the command; for `full`, also turn args.shard into (i, n)."""
    if args.command in ("grid-merge", "regrade"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never takes a GPU, also next to a running job
    if args.command in ("full", "grid", "probe", "teacher"):
        # `full` has its own, larger list: notebooks stay on `gpu_groups`
        groups = cfg["full_gpu_groups"] if args.command == "full" else cfg["gpu_groups"]
        args.shard = parse_shard(args.shard, groups)
        i, n = args.shard
        print(f"shard {i}/{n} | GPU group {i}")
        select_gpu_group({**cfg, "gpu_groups": groups}, group=i)
    elif args.command in ("smoke", "eval", "upfront", "grid-check", "pareto", "multiturn", "multiimage", "extra-grid", "loop-inspect", "agentic") or (
            args.command == "cross-gpu-check" and not args.compare):
        select_gpu_group(cfg)
    elif args.command in ("judge", "judge-validate"):
        select_idle_gpu(cfg, cfg["judge"]["min_free_gib"])  # never next to a VLM copy
    elif args.command == "train":
        if args.variant not in cfg["lora_variants"]:
            raise SystemExit(f"train needs --variant, one of {list(cfg['lora_variants'])}; got {args.variant!r}")
        # smoke.gpu_groups is a hashed block, so a server overlay cannot change it: with one set, use its gpu_groups
        server = os.environ.get("ADALOOP_SERVER")
        groups = cfg["smoke"]["gpu_groups"] if args.smoke and server in (None, "", "inara") else cfg["gpu_groups"]
        claim_gpu_group({**cfg, "gpu_groups": groups}, ROOT / cfg["train"]["out_dir"] / "gpu_locks")


def main() -> None:
    """Parse arguments and run one command."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["smoke", "splits", "eval", "full", "grid", "grid-check", "pareto", "upfront",
                                            "teacher", "train", "probe-splits", "probe", "probe-report",
                                            "multiturn", "multiturn-report", "multiimage", "judge", "judge-validate",
                                            "extra-splits", "extra-grid", "cross-gpu-check", "grid-merge", "loop-inspect",
                                            "regrade", "agentic"])
    parser.add_argument("--config", default=None, help="default: per command (full, teacher, train have their own)")
    parser.add_argument("--benchmark", default="gqa", choices=BENCHMARKS)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--loops", type=int, nargs="+", default=[3])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dev", type=int, default=None, help="extra-grid: only the first N dev items per dataset")
    parser.add_argument("--force", action="store_true", help="grid, extra-grid: run even when the pulled grid is complete")
    parser.add_argument("--grow", action="store_true", help="splits: grow configured GQA / TextVQA or extra dev pools")
    parser.add_argument("--per-split", type=int, default=None, help="grid: quick pass, first N items per benchmark x split")
    parser.add_argument("--only", choices=BENCHMARKS, help="pareto: one benchmark (two processes may share the GPU)")
    parser.add_argument("--skip-latency", action="store_true", help="pareto: no batch-1 latency pass")
    parser.add_argument("--shard", default="0/1", help="full, grid, probe, teacher: i/n, 0-based i, one GPU group per shard")
    parser.add_argument("--dir", help="judge, grid-merge, regrade: a folder of result files, relative to the repo root")
    parser.add_argument("--variant", help="train: a key of lora_variants (A, B)")
    parser.add_argument("--smoke", action="store_true", help="train: the cfg['smoke'] items, steps and eff_batch")
    parser.add_argument("--extra", action="store_true", help="upfront: the extra controller-training datasets")
    parser.add_argument("--datasets", help="extra-splits, extra-grid, upfront --extra, multiimage sets: comma-separated (default: all)")
    parser.add_argument("--tag", help="extra-grid, cross-gpu-check: suffix of the run folder")
    parser.add_argument("--compare", nargs=2, metavar=("TAG_A", "TAG_B"), help="cross-gpu-check: compare two runs")
    parser.add_argument("--grid", help="loop-inspect: grid.parquet or an item list (.json); default: the committed list")
    parser.add_argument("--all-layers", action="store_true", help="loop-inspect: every shared layer, not only the last")
    parser.add_argument("--task", choices=["androidcontrol", "vstar"], help="agentic: which task")
    parser.add_argument("--ks", type=float, nargs="+", help="agentic: keep fractions instead of the config's k_grid")
    args = parser.parse_args()
    if args.command == "agentic":
        if args.task is None:
            raise SystemExit("agentic needs --task androidcontrol or vstar")
        args.config = args.config or f"configs/agentic_{args.task}.yaml"
    if args.config is None:
        defaults = {"full": "configs/full_baseline.yaml", "teacher": "configs/train_lora.yaml",
                    "train": "configs/train_lora.yaml", "probe-splits": "configs/probe.yaml",
                    "probe": "configs/probe.yaml", "probe-report": "configs/probe.yaml",
                    "multiturn": "configs/multiturn.yaml", "multiturn-report": "configs/multiturn.yaml",
                    "multiimage": "configs/multiimage.yaml",
                    "judge": "configs/judge.yaml", "judge-validate": "configs/judge.yaml",
                    **dict.fromkeys(("extra-splits", "extra-grid", "cross-gpu-check"), "configs/extra_datasets.yaml")}
        if args.command == "upfront" and args.extra:
            defaults["upfront"] = "configs/extra_datasets.yaml"
        args.config = defaults.get(args.command, "configs/mvp.yaml")
    cfg = load_config(ROOT / args.config)
    select_gpus(cfg, args)

    from adaloop import api  # only now: this import initializes CUDA

    {"smoke": cmd_smoke, "splits": cmd_splits, "eval": cmd_eval, "full": cmd_full, "grid": cmd_grid,
     "grid-check": cmd_grid_check, "pareto": cmd_pareto, "upfront": cmd_upfront, "teacher": cmd_teacher, "train": cmd_train,
     "probe-splits": cmd_probe_splits, "probe": cmd_probe, "probe-report": cmd_probe_report,
     "multiturn": cmd_multiturn, "multiturn-report": cmd_multiturn_report, "multiimage": cmd_multiimage,
     "judge": cmd_judge, "judge-validate": cmd_judge_validate,
     "extra-splits": cmd_extra_splits, "extra-grid": cmd_extra_grid,
     "cross-gpu-check": cmd_cross_gpu_check, "grid-merge": cmd_grid_merge,
     "loop-inspect": cmd_loop_inspect, "regrade": cmd_regrade, "agentic": cmd_agentic}[args.command](api, cfg, args)


if __name__ == "__main__":
    main()
