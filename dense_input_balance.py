"""Calibrate each static input edit by balancing the two roles on disjoint prompts."""

import math
from functools import cache
from pathlib import Path

import dense_input_sort as a
from binding_portable import checksum
from width_study import read

e, c, j, cap, d = a.e, a.c, a.j, a.cap, a.d
WIDE, NARROW = WIDTHS = a.WIDTHS
FIT, SHUFFLE, CENTER, SOFT = a.METHODS
EDITS = a.EDITS
RESTORE = a.RESTORE
ROOT = a.ROOT / "calibration"
SCRIPT = Path(__file__)
DONE = ROOT / "identities.json"
GRID = 32
RAW = "raw"
key = a.key


def files(w, m):
    model, adapter = a.files(w, RESTORE)
    return model, adapter if m == RESTORE else ROOT / (key(w, m) + ".gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "previous": a.config(),
        "reference": read(a.DONE)["digest"],
        "grid": GRID,
    }


def split():
    import numpy as np

    select = np.arange(512) % 4 != 3
    labels = np.arange(384) >= 288
    gen = np.random.default_rng(a.SEED)
    shuffled = np.zeros(384, dtype=bool)
    idx = gen.choice(96, 24, replace=False)
    for k in (0, 96, 192):
        shuffled[k + idx] = True
    shuffled[288 + gen.choice(96, 24, replace=False)] = True
    return select, {FIT: labels, SHUFFLE: shuffled}


def choose(values):
    if len(values) != GRID + 1 or any(
        len(pair) != 2 or any(not 0 <= v < math.inf for v in pair) for pair in values
    ):
        raise ValueError("Bad calibration grid")
    return min(range(GRID + 1), key=lambda i: max(values[i]))


def calibrate(x, old, joint, r, anchor, fit):
    """Compute losses for all scalar choices using two endpoint predictions."""
    import numpy as np

    if x.shape != (5, 128, old.shape[1]):
        raise ValueError("Unexpected calibration histories")

    def response(v):
        return (x.reshape(-1, x.shape[-1]) @ (r @ (v - old)).T).reshape(5, 128, 4)

    ref = response(joint)
    left = response(anchor)
    right = response(fit.astype(float))
    den = [a.energy(ref[:, s]) for s in (slice(96), slice(96, 128))]
    if min(den) <= 0:
        raise ValueError("Unidentified roles")
    losses = []
    for i in range(GRID + 1):
        z = left + (right - left) * (i / GRID)
        losses.append(
            [a.energy(z[:, :96] - ref[:, :96]) / den[0], a.energy(z[:, 96:]) / den[1]]
        )
    fraction = choose(losses) / GRID
    value = (anchor + fraction * (fit.astype(float) - anchor)).astype("<f2")
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite balanced rows")
    return value, losses


def learn(x, first, old, joint, out):
    import numpy as np

    select, labels = split()
    if len(first) != 512 or x.shape[1] != 512:
        raise ValueError("Wrong development split")
    initial = a.train(x[:, select], first[select], old, joint, labels)
    mean = first[select].mean(axis=0, dtype=float)
    anchor = joint + a.project(old - joint, mean / np.linalg.norm(mean))
    _, r = np.linalg.qr(out.astype(float), mode="reduced")
    calibrated = {CENTER: initial[CENTER]}
    losses = {}
    for k in (FIT, SHUFFLE):
        calibrated[k], losses[k] = calibrate(
            x[:, ~select], old, joint, r, anchor, initial[k]
        )
    return calibrated, losses, initial[FIT]


@cache
def stage():
    study = d.previous.isolate(a)
    study.ROOT, study.DONE, study.config, study.files = ROOT, DONE, config, files
    return study


def checked(file=DONE, verify=False):
    data = stage().checked(file, verify)
    for site in data["sites"]:
        if (
            set(site["grid"]) != {FIT, SHUFFLE}
            or len(site[RAW]) != 3
            or any(not 0 <= v < math.inf for v in site[RAW])
        ):
            raise ValueError("Missing uncalibrated comparison")
        for values in site["grid"].values():
            choose(values)
    return data


def run():
    import numpy as np

    import bit_tensors

    if DONE.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    a.checked(verify=True)
    e.checked(verify=True)
    src = j.checked(verify=True)
    cap.wide.checked()
    cap.wide.native.checked()
    if {v[0] for v in c.d.inputs()} != {1} or cap.adapter(cap.WIDE) != j.files(
        WIDE, j.RESTORE
    )[1]:
        raise ValueError("Unexpected traces")
    gg = bit_tensors.library()
    old, joint = (j.load(gg, j.files(WIDE, v)[1]) for v in (j.RESTORE, j.JOINT))
    soft = j.load(gg, e.files(WIDE, e.SOFT)[1])
    traces = cap.data(cap.WIDE, cap.ON)
    rows = {k: {} for k in EDITS}
    sites = []
    for layer in e.SITES:
        lft, rgt = cap.p.f.names(layer)
        if any(not np.array_equal(old[rgt], v[rgt]) for v in (joint, soft)):
            raise ValueError("Output mismatch")
        x = cap.f.s.ordered(*traces, layer)
        target, base = joint[lft].astype(float), old[lft].astype(float)
        fitted, grid, raw = learn(
            x[list(a.SAMPLED), :512], x[1, :512], base, target, old[rgt]
        )
        for k, v in fitted.items():
            rows[k][lft] = v
        site = a.evaluate(
            x[list(a.SAMPLED), 512:],
            x[1, 512:],
            base,
            target,
            old[rgt],
            {**fitted, SOFT: soft[lft], RAW: raw},
        )
        site[RAW] = site["errors"].pop(RAW)
        sites.append({"layer": layer, "grid": grid, **site})
        print(
            "Checked",
            layer,
            choose(grid[FIT]),
            *[round(v, 5) for v in site["errors"][FIT]],
            flush=True,
        )
    avg = a.averages(sites)
    print("Mean errors", avg, flush=True)
    saved = {}
    if a.passes(avg):
        for w in WIDTHS:
            for k in EDITS:
                base = j.files(w, j.JOINT)[1]
                target = files(w, k)[1]
                sha = e.write(gg, base, target, rows[k])
                saved[key(w, k)] = {**src[j.key(w, j.JOINT)], "adapter": sha}
                if w == NARROW:
                    wide = j.load(gg, files(WIDE, k)[1])
                    narrow = j.load(gg, target)
                    if any(
                        v.tobytes() != narrow[t].tobytes()
                        for t, v in wide.items()
                        if t.endswith(".lora_a")
                    ):
                        raise ValueError("Input transfer mismatch")
    c.save(
        DONE,
        cfg,
        {"sites": sites, "pass": a.passes(avg), "files": saved},
        lambda t: checked(t, True),
    )
    print("Verified", len(saved), "exports", flush=True)


def job():
    from campaign import Work

    return Work(
        "input-sort-balance",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--input-balance"),
        (a.DONE, e.DONE, j.DONE, cap.wide.SEEN, cap.wide.native.SEEN),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
