"""Run an existing GPU-host script from an execution notebook."""
import os
import subprocess
import sys
from pathlib import Path


def run_script(
    root: Path,
    script: str,
    args: list[str],
    cuda_visible_devices: str | None = None,
) -> None:
    """Run `script` from the repo root, preserving or setting CUDA visibility."""
    env = os.environ.copy()
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    subprocess.run([sys.executable, script, *args], cwd=root, env=env, check=True)
