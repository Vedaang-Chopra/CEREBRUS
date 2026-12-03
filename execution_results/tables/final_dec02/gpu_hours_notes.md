# GPU hours: how each row was found

Convention: `wall_h` is summed job time (jobs on separate GPU pairs add up); `gpu_h = wall_h x n_gpus`.
One model copy uses 2 A40 (GPU group 0 = GPUs 0,1; group 1 = GPUs 2,3). PACE-ICE jobs used 1 H200 (141 GB).
Inara = A40 (46 GB). Snapshot time: Dec 2, 19:07:31 EST.

Measured (start and end stamps in queue JSON, log START/OK lines, or a logged `wall` field):
- All `execution_results/logs/queue/*/*.json` jobs: loop depth B128, noise rerun, compress_k075, kr_k075,
  evidence v1/v2, QAFE D1 (qafe, qafe_fix, qafe_split), the 8 QAFE ablation jobs, latency.
- grid_main noise rerun on PACE: `wall 1698.6 s` in n1_grid_noise_7360966.log.
- Cauldron grids on PACE (job 7360966): START/OK stamps in c1_cauldron_7360966(b).log (includes the Cauldron multi-image probe).
- Depth SFT v1/v2 and mix2k training: run.json mtime (start) to last history/val_history mtime (end). The sum of
  `step_s` agrees (v1 2.06 h; v2 uniform 1.88 h, which excludes validation).
- Gate sanity run: still running; the row is elapsed time from process start (17:08) to 19:07:31, so it grows.

Estimated (and how):
- set_compare: start/end lines of three attempts in 06_set_compare.log (04:31-05:18 OOM-failed but wrote rows,
  05:18-06:00, 06:02-08:16). The log shows 2 model copies on "visible GPUs 4,5,6,7"; 4 GPUs is an inference.
- grid_main rerun 0 on PACE: file mtimes, grid_smoke.log 17:15 to grid_full.log 19:33 on Nov 27 (2.3 h).
  Cross-check: 19200 answers x 0.442 s/answer = 2.36 h.
- grid_extra 13 sets (Nov 27): chain_08b.log SMOKE_OK 19:50:48 to the last set file (babyvision) 20:39.
  Judge validation (19:34-19:39) excluded.
- depth SFT v1 evals: end from `depth_sft_chain01.done` / `chain23.done` (06:01-06:02); start assumed at the end
  of training (04:44); two chains of 2 GPUs.
- depth SFT v2 base evals: ends 14:45 and 14:52 from log mtimes; start assumed 14:20.

Not counted (no reliable time, small, or outside the listed sections):
- Smoke and check runs: depth SFT overfit/quick tests (Dec 2 01:58-03:34), gate `check.log`/`check2.log`
  (17:02-17:30), v2 inspect/text checks, model-load checks, failed attempts other than set_compare.
- Smoke-queue jobs (Set A, 2 items) are one row. The smoke-queue launches of evidence and latency wrote the saved
  result files (dated 04:34-05:21 and 04:50-05:35 on Nov 30), so their time is added to the evidence v1 and latency
  rows; the later Set-B launches only resumed.
- PACE jobs outside the listed sections: nb07 Pareto (Nov 27, 2 copies), validation1 noise/grounding/key-patch,
  multi-image and agentic probes, loop inspection/capture, judge validation. Some have log wall times
  (agentic_androidcontrol 1604.7 s, agentic_vstar 277 s, multiimage 285.5 s, v1b grounding 13:05-13:35).
- Controller (8), linear adaptors (8b) and router (8e) ran on CPU on saved grids; wall time not tracked. Their GPU
  data come from grid_main (counted).
- PACE `sacct` was not queried: the ssh control sockets (`~/.ssh/cm-pace*`) were not open and PACE needs a password
  login, so only the pulled logs were used.
- Inara A40 time before Nov 29 (Set-A loop runs, full_baseline timing) is not in the listed sections.
