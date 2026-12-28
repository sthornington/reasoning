"""Export the single layer interventions and verify the adapter tensors on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory

import bit_tensors
import state_contrast as c
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

m = c.m
ROOT = m.ROOT / "sites"
DONE = ROOT / "exports.json"
FILES = {
    "site-shift": "Single, midpoint",
    "site-loss": "Single, sensitivity",
    "site-quiet": "Single, quiet",
}


def path(k):
    if k not in FILES:
        raise ValueError("Unknown site")
    return ROOT / (k + ".gguf")


def config():
    scores, selected = c.checked()
    return {
        "version": 1,
        "inputs": digest(scores),
        "layers": {k: selected[k.removeprefix("site-")] for k in FILES},
        "parents": {k: checksum(m.s.path(k)) for k in m.s.NATIVE},
    }


def combine(a, b, sites):
    if (
        len(a) != len(b)
        or not set(sites) <= set(range(len(a)))
        or len(sites) != len(set(sites))
    ):
        raise ValueError("Invalid site list")
    return [v if i in sites else u for i, (u, v) in enumerate(zip(a, b, strict=True))]


def info(k):
    size = path(k).stat().st_size
    if size != m.s.path("steps").stat().st_size:
        raise ValueError("Adapter grew")
    return {"bytes": size, "sha256": checksum(path(k))}


def checked():
    v = read(DONE)
    if v["config"] != config() or v["edits"] != {k: info(k) for k in FILES}:
        raise ValueError("Changed single layer adapter")
    return v


def run():
    import torch

    cfg = config()
    g = bit_tensors.library()
    a, b = [m.bridge.donor(g, k, device="cpu") for k in m.s.NATIVE]
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as d:
        ref = Path(d) / "reference.gguf"
        chosen = m.checked()["selection"][m.SELECTED]
        m.s.d.export(g, ref, combine(a, b, chosen))
        if checksum(ref) != checksum(m.path(m.SELECTED)):
            raise ValueError("Export did not reproduce verified six-layer file")
    for k, i in cfg["layers"].items():
        target = combine(a, b, [i])
        saved = m.s.d.export(g, path(k), target)
        if any(
            not torch.equal(u, v)
            for pair, returned in zip(target, saved, strict=True)
            for u, v in zip(pair, returned, strict=True)
        ):
            raise ValueError("Unexpected factor change")
    if cfg != config():
        raise ValueError("Changed sources")
    write(DONE, {"config": cfg, "edits": {k: info(k) for k in FILES}})
    checked()


def job():
    from campaign import Work

    return Work(
        "state-single-export", DONE, ("./torch-run", "state_sites.py"), (c.DONE,)
    )


if __name__ == "__main__":
    run()
