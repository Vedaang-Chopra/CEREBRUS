# qafe

## Purpose
QAFE owns the frozen-model D1 global-thumbnail plus local-crop foveation experiment.

## What Belongs Here
- Pure token-budget geometry and window selection.
- D1 orchestration, saved-row analysis, and plots.

## What Does NOT Belong Here
- Host model internals belong in `adaloop/` and are accessed through `adaloop.api`.
- Notebook-specific reusable algorithms belong in this package, not notebook cells.

## Layer Diagram
```mermaid
flowchart TD
    N[notebooks] --> A[api.py]
    A --> O[orchestration/d1.py]
    O --> C[core/foveate.py and core/select.py]
    A --> X[analysis/d1_tables.py]
    A --> P[plots.py]
```

## Entry Points
| File | Purpose |
|---|---|
| `api.py` | Public notebook entry points |
| `orchestration/d1.py` | Model execution and append-only rows |
| `analysis/d1_tables.py` | Matched-budget tables |

## How to Run
`python -m pytest tests/qafe`

## How to Use
```python
from qafe import api as qapi
```

## Internal Structure
| Directory / File | Responsibility |
|---|---|
| `core/` | Pure geometry and selectors |
| `orchestration/` | D1 model workflow |
| `analysis/` | Saved result tables |

## Dependencies (Internal)
| Module | Why |
|---|---|
| `adaloop.api` | Existing model, dataset, generation, and scoring APIs |
