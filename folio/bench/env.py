"""Describe the machine a result was measured on. Every benchmark result records this.

Run: python -m folio.bench.env
"""

from __future__ import annotations

import json
import platform
import socket
import subprocess

import torch
import transformers


def environment() -> dict[str, str | int | None]:
    """Host, software versions and the accelerator, as JSON-friendly values."""
    info: dict[str, str | int | None] = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "device_name": platform.processor() or None,
        "gpu_memory_bytes": None,
        "cuda": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            device="cuda",
            device_name=props.name,
            gpu_memory_bytes=props.total_memory,
            cuda=torch.version.cuda,
        )
    elif torch.backends.mps.is_available():
        info["device"] = "mps"
    return info


if __name__ == "__main__":
    print(json.dumps(environment(), indent=2))


def git_commit() -> str | None:
    """The commit being benchmarked, with "-dirty" if files have uncommitted changes.

    None outside a git repository, so results can still be written (e.g. from a copied folder).
    """
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return head + ("-dirty" if status.strip() else "")
