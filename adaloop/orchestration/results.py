"""Resolve read-only saved-result folders from configs/results.yaml."""
from pathlib import Path

from utils.io import load_config


def result_path(name: str, root: str | Path, subfolder: str | Path | None = None) -> Path:
    """First existing configured folder for `name`, optionally containing `subfolder`."""
    root = Path(root)
    settings = load_config(root / "configs" / "results.yaml")
    if name not in settings:
        raise ValueError(f"unknown saved result {name!r}; configured names are {sorted(settings)}")
    candidates = [root / "execution_results" / value for value in settings[name]]
    if subfolder is not None:
        candidates = [path / subfolder for path in candidates]
    for path in candidates:
        if path.exists():
            return path
    listed = ", ".join(str(path) for path in candidates)
    raise ValueError(f"no saved result for {name!r}; checked: {listed}")
