"""Match the tool protection constraint to the adapter used during deployment."""

import sys
from pathlib import Path

import dense_super_tools as previous
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p, f = previous.p, previous.f
ROOT = f.ROOT / "live-guard"
DONE = ROOT / "fit.json"
PLAIN, PAD, FULL = MEASURE = ("native", previous.PAD, f.RAW)
ACTIVE, BOTH, PERMUTE = ARMS = ("active", "both", "permute")
SEED = 374447
PANELS = {
    "reasoning fit": (0, 384),
    "commands fit": (384, 512),
    "reasoning probe": (512, 704),
    "commands probe": (704, 768),
}


def controller(k):
    if k not in MEASURE:
        raise ValueError("Unknown history condition")
    return previous.path(k) if k != PLAIN else None


def marker(k):
    controller(k)
    return ROOT / (k + ".json")


def path(k, tools=False):
    if k not in ARMS:
        raise ValueError("Unknown protection condition")
    return ROOT / (k + ("-tools" if tools else "") + ".gguf")


def setup(k):
    file = controller(k)
    return {
        "program": checksum(Path(__file__)),
        "key": k,
        "controller": checksum(file) if file else None,
        "history": digest(p.net.n.a.d.inputs()),
        "net": p.net.config(p.PLAIN),
        "observer": checksum(p.net.n.EXE),
        "prior": read(p.capture_file(p.PLAIN))["digest"],
    }


def observed(k, file=None):
    data = p.m.load(file or marker(k), setup(k))
    target = marker(k).with_suffix(".bin")
    if (
        len(data["rows"]) != 768
        or [r[0] for r in data["rows"]] != list(map(len, p.net.n.a.d.inputs()))
        or target.stat().st_size != 768 * 8 * p.D
        or checksum(target) != data["sha256"]
        or not 0 < data["seconds"] < 1e6
    ):
        raise ValueError("Invalid history measurement")
    return data


def collect(k):
    dest = marker(k)
    if dest.is_file():
        observed(k)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = setup(k)
    if k != PLAIN and cfg["controller"] != previous.files()[k]["sha256"]:
        raise ValueError("Unexpected deployment")
    data = p.execute(p.net.n.a.d.inputs(), controller(k), True, dest)
    p.m.save(dest, cfg, data, lambda tmp: observed(k, tmp))
    print("Verified", k, len(data["rows"]), "frozen histories", flush=True)


def config():
    return {
        "program": checksum(Path(__file__)),
        "observed": {k: read(marker(k))["digest"] for k in MEASURE},
        "fit": read(f.DONE)["digest"],
        "teacher": read(f.teacher.marker(p.FIT))["digest"],
        "seed": SEED,
        "n": 512,
        "ridge": p.RIDGE,
        "stack": checksum(Path(previous.__file__)),
    }


def features(k):
    import numpy as np

    raw = np.memmap(
        marker(k).with_suffix(".bin"), mode="r", dtype="<f4", shape=(768, 2 * p.D)
    )
    return raw[:, : p.D].astype("d"), raw[:, p.D :].astype("d")


def guard_sets(base, live):
    import numpy as np

    if (
        base.shape != live.shape
        or base.ndim != 2
        or len(base) != 768
        or not all(np.isfinite(z).all() for z in (base, live))
    ):
        raise ValueError("Unmatched guard matrices")
    prior, active = base[:512], live[:512]
    order = np.random.default_rng(SEED).permutation(live.shape[1])
    return {
        FULL: prior,
        ACTIVE: active,
        BOTH: np.vstack([prior, active]),
        PERMUTE: np.vstack([prior, active[:, order]]),
    }


def profile(base, native_res, live, residual, edited, observed_change, vectors):
    import numpy as np

    if (
        live.shape != base.shape
        or not np.array_equal(live, edited)
        or observed_change.shape != (len(live),)
        or set(vectors) != {FULL, *ARMS}
    ):
        raise ValueError("Different inputs to final projection")

    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))

    scale = np.sqrt(np.mean(residual**2, axis=1) + 1e-5)
    oldscale = np.sqrt(np.mean(native_res**2, axis=1) + 1e-5)
    shift = {k: (live @ v) / scale for k, v in vectors.items()}
    result = {}
    for label, (a, b) in PANELS.items():
        ix = slice(a, b)
        drift = live[ix] - base[ix]
        result[label] = {
            "feature_change": rms(drift) / rms(base[ix]),
            "unmodified": rms((base[ix] @ vectors[FULL]) / oldscale[ix]),
            "measured": rms(observed_change[ix]),
            "error": rms(observed_change[ix] - shift[FULL][ix]),
            **{k: rms(y[ix]) for k, y in shift.items()},
        }
    return result


def checked(file=DONE):
    data = p.m.load(file, config())
    if set(data["profile"]) != set(PANELS) or set(data["files"]) != set(ARMS):
        raise ValueError("Incomplete guard comparison")
    if any(
        not 0 <= v < 1e7 for group in data["profile"].values() for v in group.values()
    ):
        raise ValueError("Invalid protection diagnostics")
    for tools in (False, True):
        key = "tool" if tools else "standalone"
        if len({v[key] for v in data["files"].values()}) != len(ARMS):
            raise ValueError("Duplicated edit")
        for k, record in data["files"].items():
            if (
                checksum(path(k, tools)) != record[key]
                or path(k, tools).stat().st_size != record[key + "_bytes"]
            ):
                raise ValueError("Changed protection file")
    return data


def fit():
    if DONE.is_file():
        checked()
        return
    import numpy as np

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    cfg = config()
    source = {k: observed(k) for k in MEASURE}

    def scores(k):
        return np.asarray([v[0] - v[1] for _, _, v in source[k]["rows"]])

    native, native_res = features(PLAIN)
    active, res = features(PAD)
    edited, _ = features(FULL)
    sample = p.captured(p.PLAIN)
    hh = np.memmap(
        p.trace(p.PLAIN), mode="r", dtype="<f4", shape=(p.N + 512, 2 * p.D)
    ).astype("d")
    if (
        not np.array_equal(hh[p.N :, : p.D], native[:512])
        or not np.array_equal(hh[p.N :, p.D :], native_res[:512])
        or sample["rows"][p.N :] != source[PLAIN]["rows"][:512]
    ):
        raise ValueError("Original protection states did not replay")
    cases = p.items()
    data = f.teacher.checked(f.teacher.config(cases), cases, p.FIT)
    z = data["scores"]
    goals = f.targets(z[f.teacher.OPEN], z[str(data["pair"][0] + 1)])
    x = hh[: p.N, : p.D] / np.sqrt(
        np.mean(hh[: p.N, p.D :] ** 2, axis=1, keepdims=True) + 1e-5
    )
    before = [v[0] - v[1] for _, _, v in sample["rows"][: p.N]]
    gg = bit_tensors.library()
    f.checked()
    original = load(gg, f.path(FULL))
    tool = load(gg, previous.path(previous.RESET))
    records = {}
    vectors = {}
    for key, g in guard_sets(native, active).items():
        vec, meta = f.solve(x, g, before, goals)[FULL]
        vectors[key] = vec.astype("d")
        if key == FULL:
            if not np.array_equal(vec[None, :], original[previous.A]):
                raise ValueError("Did not reproduce the original rounded fit")
            continue
        mats = {**original, previous.A: vec[None, :]}
        merged = previous.merge(tool, mats)
        record = {**meta}
        for mode, label, weights in (
            (False, "standalone", mats),
            (True, "tool", merged),
        ):
            dest = path(key, mode)
            save_adapter(gg, dest, weights, len(weights))
            prior = previous.path(FULL) if mode else f.path(FULL)
            if dest.stat().st_size != prior.stat().st_size:
                raise ValueError("Changed file budget")
            record[label] = checksum(dest)
            record[label + "_bytes"] = dest.stat().st_size
        records[key] = record
    check = profile(
        native, native_res, active, res, edited, scores(FULL) - scores(PAD), vectors
    )
    p.m.save(DONE, cfg, {"files": records, "profile": check}, checked)
    print("Verified original projection and three matched alternatives", flush=True)


def jobs():
    from campaign import Work

    prev = previous.marker(previous.RESET)
    for k in MEASURE:
        yield Work(
            "live-guard-record-" + k,
            marker(k),
            (*p.net.n.job().command[:-1], "dense_live_guard.py", k),
            (prev,),
        )
        prev = marker(k)
    yield Work(
        "live-guard-fit",
        DONE,
        ("./torch-run", "dense_live_guard.py", "fit"),
        (prev, f.DONE),
    )


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    else:
        collect(sys.argv[1])
