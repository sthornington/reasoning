"""Measure a standalone GGUF on search, new decisions and both reasoning tests."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from challenge import challenge
from evaluate_gguf import check_template
from inquiry import ROOT, cases, measure, write
from mac_core import server
from skills_probe import evaluate
from training_sets import sets


def benchmark(model, label):
    out = ROOT / label
    out.mkdir(exist_ok=True, parents=True)
    with model.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    info = {"sha256": checksum, "bytes": model.stat().st_size}
    identity = out / "model.json"
    if identity.exists() and json.loads(identity.read_text()) != info:
        raise ValueError("Use a new run directory for different model bytes")
    write(identity, info)
    start = time.monotonic()
    with (
        (out / "server.log").open("w") as log,
        server(
            model,
            ".local/llama.cpp/build/bin/llama-server",
            slots=16,
            context_per_slot=768,
            log=log,
        ) as engine,
    ):
        check_template(engine)
        startup = time.monotonic() - start
        timings = {}
        for split in ("dev", "test", "confirm"):
            path = out / f"{split}.json"
            if not path.exists():
                t = time.monotonic()
                measure(engine, cases(split), path)
                timings[split] = time.monotonic() - t
        for name, items in (("pairs", challenge()), ("previous", sets()["test"])):
            path = out / f"{name}.json"
            if not path.exists():
                evaluate(engine, items, path)
    write(out / "complete.json", {**info, "startup": startup, "measurements": timings})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("label")
    args = p.parse_args()
    if not args.label.isidentifier():
        p.error("Use a simple run identifier")
    benchmark(args.model, args.label)
