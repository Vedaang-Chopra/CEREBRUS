# AdaLoop-VLM

Adaptive Looped VLM: a controller chooses visual-token budget `k` and loop count `R` on the
varloop backbone. See `docs/VISION.md` for the research framing and `docs/DEC3_MVP.md` for the current build spec.

- Previous project (CEREBRUS): branch `cerebrus-v0`, tag `cerebrus-v1-final`.
- Legacy code notes: `docs/reference/old_code.md`.
- Runs happen on the Inara GPU host, not locally. Setup: `conda env create -f environment.yml`.

Layout: `adaloop/{load,hooks}.py`, `adaloop/{controller,data,eval}/`, `tests/`, `configs/`, `notebooks/`, `scripts/`.
