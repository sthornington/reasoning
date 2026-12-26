"""Fetch pinned checkpoints with resumable, verified downloads."""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS = {
    "middle": (
        "mistralai/Ministral-3-8B-Reasoning-2512",
        "f92c85ca4ef2ea45cb3f5ac7445ff8243a997460",
    ),
    "dense": (
        "mistralai/Ministral-3-14B-Reasoning-2512",
        "5d85865c0abc856c74b7e34088d66660f3d6db40",
    ),
    "student": (
        "mistralai/Ministral-3-3B-Reasoning-2512",
        "e050096d628a3d9f2bd6ee4123ffe09c252edfab",
    ),
    "teacher": (
        "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
        "ff433f5493e25d631c9f12b5d55c674229923d02",
    ),
}
DEFAULT_ROOT = Path.home() / ".cache/reasoning/models"
CURL = [
    "curl",
    "-fsSL",
    "--connect-timeout",
    "15",
    "--speed-time",
    "60",
    "--speed-limit",
    "1024",
    "--retry",
    "4",
    "--retry-delay",
    "2",
    "--retry-all-errors",
]


def verify(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as stream:
        if "lfs" in item:
            return (
                hashlib.file_digest(stream, "sha256").hexdigest() == item["lfs"]["oid"]
            )
        return (
            hashlib.sha1(f"blob {item['size']}\0".encode() + stream.read()).hexdigest()
            == item["oid"]
        )


def fetch(role, root, workers, chunk):
    repo, rev = MODELS[role]
    out = root / repo.split("/")[1] / rev
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads(
        subprocess.check_output(
            CURL
            + [f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"]
        )
    )
    items = [
        x
        for x in info
        if x["type"] == "file" and x["path"] != "consolidated.safetensors"
    ]
    items.sort(key=lambda x: x["size"])
    start = time.monotonic()
    print(
        f"{role}: {len(items)} files, {sum(x['size'] for x in items) / 1e9:.2f} GB -> {out}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in items:
            rel, size = item["path"], item["size"]
            if Path(rel).is_absolute() or ".." in Path(rel).parts:
                raise ValueError("Invalid repository path")
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{rel}"
            if verify(dest, item):
                print("verified existing", rel, flush=True)
                continue
            tmp = dest.with_suffix(dest.suffix + ".part")
            if size <= chunk:
                subprocess.run(CURL + ["-o", str(tmp), url], check=True)
            else:
                # A marker is written only after a complete range has been stored.
                partdir = dest.parent / f".{dest.name}.ranges-{chunk}"
                partdir.mkdir(exist_ok=True)
                if not tmp.exists():
                    for marker in partdir.glob("*.done"):
                        marker.unlink()
                    tmp.touch()

                def piece(
                    offset, size=size, partdir=partdir, url=url, rel=rel, tmp=tmp
                ):
                    length = min(chunk, size - offset)
                    marker = partdir / f"{offset}.done"
                    if marker.exists():
                        return
                    data = subprocess.check_output(
                        CURL
                        + [
                            "--range",
                            f"{offset}-{offset + length - 1}",
                            "--max-filesize",
                            str(length),
                            url,
                        ]
                    )
                    if len(data) != length:
                        raise ValueError(
                            f"{rel}@{offset}: {len(data)} bytes, expected {length}"
                        )
                    with tmp.open("r+b", buffering=0) as f:
                        f.seek(offset)
                        if f.write(data) != length:
                            raise OSError("short write")
                    marker.touch()

                list(pool.map(piece, range(0, size, chunk)))
            if not verify(tmp, item):
                if size > chunk:
                    for marker in partdir.glob("*.done"):
                        marker.unlink()
                raise ValueError(
                    f"Digest mismatch for {rel}. A retry will fetch all ranges again."
                )
            tmp.replace(dest)
            if size > chunk:
                for marker in partdir.glob("*.done"):
                    marker.unlink()
                partdir.rmdir()
            print(
                f"{time.monotonic() - start:.1f}s verified {rel} {size:,}", flush=True
            )
    print(f"{role} COMPLETE {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=MODELS)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--chunk-mib", type=int, default=64)
    args = parser.parse_args()
    fetch(args.role, args.root, args.workers, args.chunk_mib * 2**20)
