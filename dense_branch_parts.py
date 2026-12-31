"""Hold either the original base output or the original scaled adapter output."""

import math
import struct
import sys
from pathlib import Path

import dense_cutoff_clamp as earlier
from binding_portable import checksum
from width_study import read

direct, rank, fresh, prior = earlier.direct, earlier.rank, earlier.fresh, earlier.prior
PEAK, c = earlier.PEAK, earlier.c
SOURCE = Path("dense_branch_parts.cpp")
ARM = "positive"
RULES = ("unchanged", "base zero", "adapter zero", "base double", "adapter double")
SCORE = struct.Struct("<i10f")
FEATURE = 4864
HIDDEN = 3072
STATE = 4 * (FEATURE + 4 * HIDDEN)
STRIDE = 3 * STATE + 4 * SCORE.size
N = 384


def folder(panel):
    if panel not in prior.LABELS:
        raise ValueError("Wrong panel")
    return rank.ROOT / "parts" / panel


def marker(panel):
    return folder(panel) / "parts.json"


def trace(panel):
    return folder(panel) / "states.bin"


def setup(panel, build=False):
    mod = fresh.clone(earlier)
    mod.SOURCE = SOURCE
    mod.folder = lambda p, k: folder(p)
    calc, files, cfg = mod.setup(panel, ARM, build)
    if cfg["site"][:2] != [25, 24]:
        raise ValueError("Wrong attention site")
    return (
        calc,
        files,
        {
            "previous": cfg,
            "study": checksum(Path(__file__)),
            "controls": read(earlier.marker(panel, ARM))["digest"],
        },
    )


def validate(path, rows, baseline, n):
    rows = earlier.trial.tap.verify(rows, n * 5)
    values = {k: rows[j::5] for j, k in enumerate(RULES)}
    if values["unchanged"] != baseline["unchanged"]:
        raise ValueError("Changed baseline")
    if path.stat().st_size != n * STRIDE + 8:
        raise ValueError("Bad trace size")
    with path.open("rb") as f:
        for i in range(n):
            f.seek(STATE, 1)
            for dose in ("zero", "double"):
                if f.read(SCORE.size) != SCORE.pack(*baseline[dose][i]):
                    raise ValueError("Normal dose did not reproduce")
                f.seek(STATE, 1)
                if f.read(SCORE.size) != SCORE.pack(*baseline["fixed " + dose][i]):
                    raise ValueError("Both components did not reproduce full clamp")
        error = struct.unpack("<d", f.read())[0]
    if not math.isfinite(error) or not 0 <= error <= 1e-6:
        raise ValueError("Residual mismatch")
    return values, error


def checked(panel, path=None):
    doc = c.load(path or marker(panel), setup(panel)[2])
    if checksum(trace(panel)) != doc["trace"]:
        raise ValueError("Corrupt states")
    values, error = validate(trace(panel), doc["rows"], earlier.checked(panel, ARM), N)
    if error != doc["error"]:
        raise ValueError("Different error")
    return values


def run(panel):
    dest = marker(panel)
    if dest.exists():
        return checked(panel)
    calc, files, cfg = setup(panel, True)
    src = direct.source(panel)
    src.checked(PEAK)
    tmp = trace(panel).with_suffix(".partial")
    rows = calc.forward(
        PEAK, files, tmp, dest.with_suffix(".log"), (src.trace(PEAK), 25, 24)
    )
    _, error = validate(tmp, rows, earlier.checked(panel, ARM), N)
    tmp.replace(trace(panel))
    c.save(
        dest,
        cfg,
        {"rows": rows, "error": error, "trace": checksum(trace(panel))},
        lambda p: checked(panel, p),
    )
    print(
        "Reproduced original and whole-branch interventions, split residual error",
        panel,
        error,
        flush=True,
    )


def job(panel):
    from campaign import Work

    return Work(
        "branch-parts-" + panel,
        marker(panel),
        (*earlier.trial.tap.cap.d.CMD[:-1], "dense_branch_parts.py", panel),
        (earlier.marker(panel, ARM),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
