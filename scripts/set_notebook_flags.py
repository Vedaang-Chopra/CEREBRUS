"""Copy a notebook with some top-level `NAME = value` assignments replaced (run flags such as RUN_FULL=True)."""
import json
import re
import sys
from pathlib import Path


def set_flags(src: Path, dst: Path, flags: dict[str, str]) -> None:
    """Write `src` to `dst` with each `NAME = ...` line of a code cell set to the given value."""
    nb = json.loads(src.read_text())
    found = set()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell["source"]).split("\n")
        for i, line in enumerate(lines):
            for name, value in flags.items():
                if re.match(rf"^{name}\s*=", line):
                    lines[i] = f"{name} = {value}"
                    found.add(name)
        cell["source"] = "\n".join(lines)
        cell["outputs"], cell["execution_count"] = [], None
    missing = set(flags) - found
    if missing:
        raise ValueError(f"{src}: no top-level assignment for {sorted(missing)}")
    dst.write_text(json.dumps(nb, indent=1))
    print(f"{dst}: set {flags}")


if __name__ == "__main__":
    src, dst, *pairs = sys.argv[1:]
    set_flags(Path(src), Path(dst), dict(pair.split("=", 1) for pair in pairs))
