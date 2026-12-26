"""Fetch Theta-200M, its LAPE tensors and the pinned upstream source."""

import argparse
import os
import subprocess
from pathlib import Path

from download import DEFAULT_ROOT, MODELS, fetch
from theta_check import REV

COMMIT = "e389fc60f3961e72bec04a58a647c07d8971f879"

SIZES = {
    "200M": REV,
    "1B": "6b6fbed7fe42b1e3a42753a626fa50c0ac743543",
    "3B": "9b4d99992ce291f616db9218e8b4ba546d3dd9f2",
}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sizes", nargs="*", default=["200M"])
    a = p.parse_args()
    src = Path(".local/theta-src")
    if not src.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/weightspacelabs/theta.git", src],
            check=True,
        )
        subprocess.run(["git", "-C", src, "checkout", COMMIT], check=True)
    if (
        subprocess.check_output(
            ["git", "-C", src, "rev-parse", "HEAD"], text=True
        ).strip()
        != COMMIT
    ):
        raise ValueError("Unexpected Theta source revision")
    for size in a.sizes:
        revision = SIZES[size]
        name = f"theta-{size}"
        MODELS[name] = (f"weightspacelabs/{name}", revision)
        old = DEFAULT_ROOT / "theta-200M" / REV / "preprocessing"
        new = DEFAULT_ROOT / name / revision / "preprocessing"
        new.mkdir(exist_ok=True, parents=True)
        for filename in ("lape_index.json", "lape.safetensors", "lape_config.json"):
            if (old / filename).exists() and not (new / filename).exists():
                os.link(old / filename, new / filename)
        # The downloader verifies even reused files against the requested revision.
        fetch(name, DEFAULT_ROOT, 8, 32 * 2**20)
