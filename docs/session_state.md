# Session state — Dec 2, 2026, evening EST

## Mandate
Training-free experiments for the Dec 3 paper (Vedaang, Nov 30): run on Inara GPUs 0-3 only; agent may launch full runs
after a Set-A smoke; push after smoke; report = docs only (`docs/RESULTS.md`). Post-training is Vedaang's workstream (GPUs 4-7).

## Where things are
- Mac and GitHub `main`: code, configs, notebooks and docs for experiments 1-6 (Hermes batches 060a-060i, 061a, 062a).
- Inara `/coc/scratch/vchopra/cerberus_v2` on `main`. Run outputs (git-ignored) under `execution_results/`:
  `01_looping/{loop_depth_b128,noise_rerun}`, `02_pruning/{k075,latency_b1}` (k x R k=.75 rows are in `k075/` too),
  `04_post_training_encoder/{evidence_v2,qafe_d1}`. Backups: `evidence/` (v1, invalid keymap),
  `qafe_d1_v1_centercrop_20261130/`, `qafe_d1_screenspot_with_dups_20261130.jsonl`, `qafe_d1_smoke_superseded_20261130/`.
- Final tables: Inara `execution_results/tables/final_nov30/`; Mac copy `execution_results/inara_pull/nov30/tables/`.
- Queue: `scripts/run_queue.py` with `configs/queue_{smoke,overnight,evidence_v2,qafe_fix,qafe_split}.yaml`; status under
  `execution_results/logs/queue/`. Every runner resumes from saved rows.
- Pytest on Inara: `PYTHONPATH=execution_results/tools/pytest_pkg:. CUDA_VISIBLE_DEVICES=0 <learning_env python> -m pytest tests --ignore=tests/adaloop/test_pool.py`
  (tiny-model tests fail on `causal_conv1d` CUDA-only kernels; environment issue).

## Results
All in `docs/RESULTS.md` (sections 1-10 Nov 30; section 11 earlier records). Exploratory, dev only.

## Dec 2 update
- Linear h_last adaptors A (correctness) and B (cost-aware stop): `scripts/stop_gate.py --steps 4`, commit 74b0606, results RESULTS §8b. No win over fixed R3 at matched FLOPs; no transfer to unseen tasks. Notebook `03_training_adaptor/01_stop_or_loop.ipynb` Step-12 ready for Vedaang to run. 10k GPU capture and LoRA/joint SFT on hold pending Vedaang's decision.

- Variable-depth SFT pilot (uniform, progressive; GQA+TextVQA, 256 items): RESULTS §8c. No accuracy gain at any R; progressive makes the depth curve monotone by lowering R1. Confound: gold target = answers[0] (TextVQA minority answer on 20%). Data builders for text-only/agentic smoke OK; xLAM gated. Notebook `03_training_adaptor/04_depth_sft.ipynb` ready for Vedaang. Full 10k run on hold.

- Depth SFT v2 (RESULTS §8d): grader-matched targets fixed v1's loss; standard R3-only SFT gives the same gain as
  uniform/progressive, so no depth adaptation shown. Stopped by Vedaang. 2k mixture built (`execution_results/depth_sft_data/mix2k/`).
- Upfront compute router (§8e): no gain over best fixed budget.
- **Active: learned layer-17 exit gate** (§8f, decisions Dec 2, spec `.hermes/plans/067_halting_gate.md`, commits 252cb66,
  e0136bc). GPU checks PASS (causality by gradient, gate+LoRA gradient flow, KV depth). Sanity run on Inara GPUs 0,1:
  `scripts/halt_sft.py train --stage sanity`, log `execution_results/halt_sft/logs/sanity_lam0.1.log`, out
  `execution_results/halt_sft/sanity_lam0.1/`. Step-0 oracle headroom +4.0 points over R5.
- Notebooks ready for Vedaang (read saved files only): `03_training_adaptor/04_depth_sft.ipynb` (v2 sections),
  `05_compute_router.ipynb`, `06_halting_gate.ipynb` (after the sanity run finishes and data is pulled).
- Not pushed: all commits since cdf5293 are local + Inara only.

## Next
0. Exit gate: read sanity validation at steps 20/40/60 (does q separate items or collapse to one depth?); if it
   collapses to R5, raise λ or lower gate lr; then mix2k (`--stage mix2k`, 1 epoch, ~5 h), then a λ sweep. Cut sanity
   val to ~32 items for later runs (198 items take ~25 min per validation).
1. Vedaang: fix the reading of the 2% preregistration margin, then write the verdict line in RESULTS section 2.
2. Paper: teammates write from RESULTS; figures in `execution_results/inara_pull/nov30/figures/` (`notebooks/mvp_results.ipynb`).
3. Done since 13:30: QAFE ablations (`configs/queue_qafe_ablations.yaml`, RESULTS 7b), noise-corrected oracle (23 datasets), QAFE ChartQA regrade; all analysis notebooks and `mvp_results` PASS at 20:51.
5. Open: fix `04_loop_results` row filter to include `exp_noise`; refresh RESULTS section 7 ChartQA with relaxed_clean; polish draft figures for the paper.
4. Inara reboot at ~10:53 killed all tmux sessions (also Vedaang's `gym_rivertam`, `shastra_jupyter`, `simontam_tunnel`).
