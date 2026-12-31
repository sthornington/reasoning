"""Hold the final feed-forward branch fixed while repeating the original doses."""

import math
import struct
import sys
from pathlib import Path

import dense_cutoff_direction as direct
from binding_portable import checksum
from width_study import read

prior, rank, trial, fresh = direct.summary, direct.rank, direct.trial, direct.fresh
RULES = ("unchanged", "zero", "fixed zero", "double", "fixed double")
SOURCE = Path("dense_cutoff_clamp.cpp")
PEAK = trial.tap.PEAK
c = trial.c


def folder(panel, arm):
    if arm not in rank.ARMS or panel not in prior.LABELS:
        raise ValueError("Invalid arm")
    return rank.ROOT / "clamp" / panel / arm


def marker(panel, arm):
    return folder(panel, arm) / "results.json"


def reference(panel, arm):
    return (trial, arm) if panel == "original" else fresh.stage(arm)


def setup(panel, arm, build=False):
    src = direct.source(panel)
    work = fresh.clone(trial.tap)
    work.SOURCE = SOURCE
    work.data = src.data
    work.folder = lambda k: folder(panel, arm)
    cfg, files = work.setup(PEAK, build)
    module, key = reference(panel, arm)
    return (
        work,
        files,
        {
            "runtime": cfg,
            "program": checksum(Path(__file__)),
            "arm": arm,
            "panel": panel,
            "site": rank.checked()[arm],
            "old": read(module.marker(key))["digest"],
            "predictor": read(direct.marker(panel))["digest"],
        },
    )


def validate(record, baseline, n):
    rows = trial.tap.verify(record["rows"], len(RULES) * n)
    sets = {k: rows[i :: len(RULES)] for i, k in enumerate(RULES)}
    if any(sets[k] != baseline[k] for k in ("unchanged", "zero", "double")):
        raise ValueError("Changed normal computation")
    if len(record["errors"]) != n or not all(
        math.isfinite(e) and 0 <= e <= 1e-6 for e in record["errors"]
    ):
        raise ValueError("Failed clamp")
    return sets


def checked(panel, arm, path=None):
    _, _, cfg = setup(panel, arm)
    module, key = reference(panel, arm)
    return validate(
        c.load(path or marker(panel, arm), cfg), module.checked(key), trial.data.N
    )


def run(panel, arm):
    target = marker(panel, arm)
    if target.is_file():
        return checked(panel, arm)
    calc, files, cfg = setup(panel, arm, True)
    src = direct.source(panel)
    src.checked(PEAK)
    l, h, _ = cfg["site"]
    dst = target.with_suffix(".bin")
    rows = calc.forward(
        PEAK, files, dst, target.with_suffix(".log"), (src.trace(PEAK), l, h)
    )
    errors = struct.unpack(f"<{src.data.N}d", dst.read_bytes())
    c.save(
        target,
        cfg,
        {"rows": rows, "errors": list(errors)},
        lambda p: checked(panel, arm, p),
    )
    print(
        "Verified normal and fixed FFN output, restoration",
        panel,
        arm,
        max(errors),
        flush=True,
    )


def jobs():
    from campaign import Work

    for arm in ("positive", "negative", "neutral"):
        for panel in prior.LABELS:
            mod, key = reference(panel, arm)
            yield Work(
                "cutoff-clamp-" + panel + "-" + arm,
                marker(panel, arm),
                (*trial.tap.cap.d.CMD[:-1], "dense_cutoff_clamp.py", panel, arm),
                (direct.marker(panel), mod.marker(key)),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
