"""Repository root (found from this file, not from the working directory) and saved-file lookups."""
from pathlib import Path


def find_repo_root() -> Path:
    """Return the nearest folder above this file that holds pyproject.toml."""
    here = Path(__file__).resolve()
    for folder in here.parents:
        if (folder / "pyproject.toml").is_file():
            return folder
    raise FileNotFoundError(f"no pyproject.toml above {here}")


def require_saved(path: str | Path, made_by: str) -> Path:
    """`path` if it exists; else stop with a message naming it and the file or command that makes it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no saved data at {path}. Make it with: {made_by}")
    return path


def latest_saved(folder: str | Path, pattern: str, made_by: str) -> Path:
    """The newest file of `folder` matching `pattern` (names that carry a git hash); stops like `require_saved`."""
    found = sorted(Path(folder).glob(pattern), key=lambda path: path.stat().st_mtime)
    if not found:
        raise FileNotFoundError(f"no saved data at {Path(folder) / pattern}. Make it with: {made_by}")
    return found[-1]
