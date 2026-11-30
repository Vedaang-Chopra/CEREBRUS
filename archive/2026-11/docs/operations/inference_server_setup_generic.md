# Rivertam inference server — generic setup plan (handoff for one agent session)

Self-contained and model-agnostic: copy it into any project. Fill in **Inputs**, then execute top to bottom.
Report to the user after each milestone.

## Inputs (ask the user for anything left blank)

| Name | Meaning | Value |
|---|---|---|
| `MODEL_ID` | Hugging Face repo to serve | |
| `REVISION` | commit hash (blank = current `main`, then pin it) | |
| `SERVED_NAME` | model name clients send | |
| `USE_CASE` | chat / agent with tool calls / batch eval / vision | |
| `CONTEXT` | longest prompt + output needed, in tokens | |
| `CONCURRENCY` | expected parallel requests | |
| `COPIES` | model copies | 2 |

`MODEL_SLUG` below = a short folder name for the model.

## Goal

Serve `MODEL_ID` on Rivertam as **2 copies across all 8 GPUs (4 GPUs each)** behind one OpenAI-compatible
endpoint with vLLM, callable from the user's laptop.

Done when, from the laptop:
```python
from openai import OpenAI
c = OpenAI(base_url="http://localhost:8000/v1", api_key=KEY)   # via ssh tunnel
c.models.list()
c.chat.completions.create(model=SERVED_NAME, messages=[{"role": "user", "content": "2+2?"}])
```
works, both copies are serving, and a short concurrency benchmark is recorded.

Out of scope: Prometheus/Grafana, multi-node, weight sync, automatic model swapping.

## Hard rules

- **Everything lives under `/coc/scratch/vchopra/host_models`**: envs, model copies, caches, logs, tmp, configs, scripts.
  Never write to `/nethome/dgarg39` (shared, nearly full) or `/home`.
- The `dgarg39` account and its conda (`/coc/scratch/dgarg/miniconda3`) are **shared with other people**.
  Do not modify existing envs, `~/.bashrc`, or other users' dirs. Use base `conda` only to create a new env with `-p`.
- Other directories under `/coc/scratch/vchopra` are read-only for this task.
- Before using GPUs, run `nvidia-smi`. If someone else is on a GPU, stop and ask.
- Do not requantize, patch the engine, or switch engine or model without asking.
- Max 2 attempts per approach, then stop and report. Ask before `rm -rf`. Never print the API key.

## Access

- From the laptop: `ssh rivertam` (alias in `~/.ssh/config`, passwordless, works with `-o BatchMode=yes`).
- `/coc/scratch` is NFS, shared with Inara (`ssh inara`). Slow for big greps; target exact paths.
- No systemd for long-running processes. Use `tmux`.

## Hardware (checked 2026-11-25; recheck in M0)

| Item | Value |
|---|---|
| GPUs | 8× RTX 2080 Ti, 11 GiB each, compute capability **7.5 (Turing)**, driver 575.57.08 / CUDA 12.9 |
| Topology | two PCIe-switch islands: GPUs 0–3 and 4–7; no NVLink. Never span a copy across islands |
| CPU / RAM | 48 cores, 376 GB RAM |
| Disk | `/coc/scratch` NFS, ~11 TB free |

## Choosing a model (M0 — most failures are decided here)

Each copy gets 4 × 11 GiB = **44 GiB**. Leave room for KV cache and activations: aim for **weights ≤ ~28 GiB**
(rough guide, not measured).

| Weight format | On Turing | Rough size limit per copy |
|---|---|---|
| FP16 | works | ~14B parameters |
| AWQ / GPTQ (4-bit, 8-bit) | usually works | ~30B at 8-bit; larger at 4-bit if context stays short |
| FP8 | only if vLLM's Marlin path accepts it; verify | check |
| BF16-only, NVFP4/MXFP8, Hopper/Blackwell-only models | **do not pick** | — |

Check every candidate (Qwen, Gemma, other) **before downloading**:
1. Architecture is listed in the installed vLLM release's supported models (not only on `main`).
2. The model's code and `quant_method` have no minimum GPU capability above 75
   (grep the model and quantization files for `get_min_capability`, `capability`, `bfloat16`).
3. Turing has no BF16: it runs with `--dtype float16`. Some models trained in BF16 overflow in FP16
   (**Gemma 2/3 are known to produce NaNs or garbage**; test before committing, or pick a quant/model that is FP16-safe).
4. Mixture-of-experts: size by **total** parameters, not active ones.
5. Attention heads divisible by the tensor-parallel size (4).
6. License and gated access: if the repo is gated, the user accepts the terms and provides the token themselves.

Report 1–3 candidates with size, format, context and expected fit. **The user picks.**

## Target layout

```
/coc/scratch/vchopra/host_models/
  envs/vllm-<version>/    conda env, python 3.12 (shared across models)
  models/<MODEL_SLUG>/<revision>/   real files, one pinned revision
  cache/{hf,vllm,triton,inductor,pip,xdg}/
  tmp/                    TMPDIR
  logs/                   one log per server start, timestamped
  configs/<MODEL_SLUG>.env   port, GPUs, model path, revision, serve flags (no secrets)
  configs/api_key         chmod 600
  scripts/{env,serve,stop,status}.sh, bench.py     take MODEL_SLUG as an argument
  results/<MODEL_SLUG>/   env manifest, correctness, benchmarks
  README.md               how to start/stop/use; one section per model
```

Reuse what already exists here. Never overwrite another model's config or results.

`scripts/env.sh` exports: `HF_HOME`, `HF_HUB_CACHE`, `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`,
`TORCHINDUCTOR_CACHE_DIR`, `XDG_CACHE_HOME`, `PIP_CACHE_DIR`, `TMPDIR`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
Set `HF_HUB_OFFLINE=1` in the serve script (not during download).

## Milestones

### M0 — Preflight and model choice (read-only)
1. `ssh rivertam`: `nvidia-smi`, `which tmux`, `ss -ltn | grep -E ':800[0-9]'` (default port 8000).
2. Latest stable vLLM release; confirm it still supports capability 7.5 and ships a CUDA ≤ 12.9 wheel
   (as of 0.34.0 the default PyPI wheel is CUDA 12.9; a CUDA 13 wheel needs driver 580+).
3. Run the model checks above. Report model, revision, vLLM version, port. Wait for the user's pick.

### M1 — Environment and model
1. `source scripts/env.sh` first.
2. If no suitable env exists: `conda create -p .../envs/vllm-<version> python=3.12 -y`, then
   `pip install "vllm==<version>" openai requests`.
3. Download the pinned revision into `models/<MODEL_SLUG>/<revision>/` (`hf download --revision --local-dir`). Verify file sizes.
4. If `configs/api_key` is missing:
   `python -c "import secrets;print(secrets.token_urlsafe(32))" > configs/api_key && chmod 600 configs/api_key`.
   The user copies it: `scp rivertam:<path> ~/.rivertam_api_key`.
5. Write `results/<MODEL_SLUG>/env_manifest.json` (python, torch, vllm, transformers, CUDA, revision).

### M2 — One copy on GPUs 0–3
```bash
export VLLM_API_KEY="$(cat configs/api_key)"   # env var keeps the key out of `ps` on a shared box
CUDA_VISIBLE_DEVICES=0,1,2,3 vllm serve <model_dir> \
  --served-model-name <SERVED_NAME> \
  --host 127.0.0.1 --port 8001 \
  --tensor-parallel-size 4 --dtype float16 \
  --max-model-len <CONTEXT> --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 --enable-prefix-caching
```
Add only what the model needs: `--reasoning-parser`, `--tool-call-parser` + `--enable-auto-tool-choice`,
`--trust-remote-code` (ask first: it runs repo code), `--limit-mm-per-prompt`.

If it fails, change one thing per attempt:
- Attention backend (FlashAttention-2 needs capability 80): let vLLM auto-pick, then `VLLM_ATTENTION_BACKEND=TRITON_ATTN`.
- OOM: lower `--max-model-len`, then `--max-num-seqs`, then try `--enforce-eager`.
- Quantization or dtype rejected: stop; propose another quant or model.

### M3 — Correctness gate (before M4)
1. 5 fixed prompts (math, factual, reasoning, code, and one matching `USE_CASE`), `temperature=0`:
   coherent, no NaN, no repeated-token garbage, sane `finish_reason`.
2. One long prompt near `CONTEXT`.
3. Tool calls, JSON output or an image, if `USE_CASE` needs them.
4. Optional quality check: a small fixed eval compared with the model card or a trusted reference.
5. Save to `results/<MODEL_SLUG>/correctness_<date>.json`.

### M4 — Two copies
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 vllm serve <model_dir> ... \
  --tensor-parallel-size 4 --data-parallel-size 2 --port 8000
```
One process, one port, vLLM balances across copies. Confirm with `nvidia-smi` that each copy stays inside one island.
If data-parallel mode fails, run two processes (ports 8001 and 8002) and ask before adding a LiteLLM proxy.

### M5 — Benchmark
`scripts/bench.py` (client side): 64 prompts, `max_tokens=256`, `temperature=0`, concurrency 1, 8, 32, 64.
Record requests/s, output tokens/s, TTFT mean/p50/p95, inter-token latency, end-to-end latency, errors.
Compare 1 copy with 2 copies. Save JSON plus a short table in `results/<MODEL_SLUG>/BENCHMARKS.md`.

### M6 — Laptop access, ops, README
1. Tunnel: `ssh -N -L 8000:localhost:8000 rivertam`; run the Goal snippet on the laptop.
2. `serve.sh` / `stop.sh` / `status.sh`: source `env.sh`, read `configs/<MODEL_SLUG>.env`, log to
   `logs/`, run in tmux `vllm-<MODEL_SLUG>`. Stop with SIGINT, wait, then SIGTERM.
3. Recovery test: stop, confirm GPU memory is freed, start, check `/health`.
4. README: commands, tunnel and client example (key read from file or env var), exact serve config,
   limitations, benchmark summary, troubleshooting.
5. Leave the server running only if the user wants it (the GPUs are shared). State which.

Direct access from another host needs `--host 0.0.0.0`; ask first. Do not open firewall rules.

## Final report

Endpoint, `SERVED_NAME`, API key file path, one table of measured numbers, correctness result,
limitations (dtype, context, quantization, disabled features), next steps.
