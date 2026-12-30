"""Isolate the teacher contribution from the subtraction shared by the fitted rows."""

import sys
from pathlib import Path

import dense_family_trial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

v, r, m = t.v, t.f.r, t.m
ROOT = t.f.ROOT / "additive"
DONE = ROOT / "edits.json"
EFFECT, ANSWER, REVERSE, HALF = ARMS = (
    "effect-alone",
    "answer-alone",
    "opposite",
    "half",
)
ORDER = (*ARMS, r.RESET)
SOURCES = (r.EFFECT, r.ANSWER, r.ZERO)


def path(k):
    if k not in ORDER:
        raise ValueError("Unknown edit")
    return r.path(r.PAD) if k == r.RESET else ROOT / (k + ".gguf")


def marker(k, tools=False):
    path(k)
    return ROOT / (k + ("-tools" if tools else "") + ".json")


def layout():
    src = r.checked()["edits"]
    return {
        "program": checksum(Path(__file__)),
        "sources": {key: src[key]["sha256"] for key in SOURCES},
    }


def combine(rows):
    import numpy as np

    a, b, z = [rows[k].astype("d") for k in SOURCES]
    if (
        a.ndim != 1
        or b.shape != a.shape
        or z.shape != a.shape
        or not np.isfinite([a, b, z]).all()
    ):
        raise ValueError("Invalid adapter rows")
    target = {EFFECT: a - z, ANSWER: b - z, REVERSE: z - a, HALF: a - z * 0.5}
    rounded = {k: w.astype("<f2") for k, w in target.items()}
    if any(not np.isfinite(w).all() for w in rounded.values()) or not np.array_equal(
        rounded[EFFECT], -rounded[REVERSE]
    ):
        raise ValueError("Inconsistent rounding")
    return {
        k: (
            w,
            float(
                np.linalg.norm(w - target[k]) / max(1e-12, np.linalg.norm(target[k]))
            ),
        )
        for k, w in rounded.items()
    }


def files(file=DONE):
    doc = m.load(file, layout())
    if (
        set(doc) != set(ARMS)
        or len({x["sha256"] for x in doc.values()}) != len(ARMS)
        or any(
            path(k).stat().st_size != r.path(r.PAD).stat().st_size
            or checksum(path(k)) != item["sha256"]
            or not 0 <= item["error"] < 0.001
            for k, item in doc.items()
        )
    ):
        raise ValueError("Adapter check failed")
    return doc


def build():
    if DONE.exists():
        return files()
    import numpy as np

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    cfg = layout()
    gg = bit_tensors.library()
    ROOT.mkdir(parents=True, exist_ok=True)
    src = {k: load(gg, r.path(k)) for k in SOURCES}
    key = r.f.prior.A
    rows = {k: w[key][4].copy() for k, w in src.items()}
    for weights in src.values():
        weights[key][4] = 0
    base = src[r.EFFECT]

    def equal(weights):
        if weights.keys() != base.keys() or any(
            not np.array_equal(weights[n], w) for n, w in base.items()
        ):
            raise ValueError("Unexpected difference outside teacher row")

    for weights in src.values():
        equal(weights)
    info = {}
    for k, (w, error) in combine(rows).items():
        matrices = {**base, key: base[key].copy()}
        matrices[key][4] = w
        save_adapter(gg, path(k), matrices, len(matrices))
        back = load(gg, path(k))
        if not np.array_equal(back[key][4], w):
            raise ValueError("Wrong row")
        back[key][4] = 0
        equal(back)
        info[k] = {"sha256": checksum(path(k)), "error": error}
    m.save(DONE, cfg, info, files)
    print("Verified isolated contributions", len(info), flush=True)


def config(k, kind):
    sha = v.identity(r.PAD) if k == r.RESET else files()[k]["sha256"]
    base = v.tool.config(v.tool.RESET, kind) if kind == "tools" else t.config(r.PAD)
    return dict(
        base, role="isolated-" + k, adapter=sha, study=read(DONE)["digest"], condition=k
    )


def verified(k, file=None):
    import math

    doc = m.load(file or marker(k), config(k, "scores"))
    ref = read(t.marker(r.PAD))
    rows = doc["rows"]
    if (
        digest(ref["data"]) != ref["digest"]
        or not 0 < doc["seconds"] < 1e6
        or len(rows) != t.OLD + t.N
        or any(
            a[0] != b[0] or len(a[2]) != len(b[2]) or not all(map(math.isfinite, a[2]))
            for a, b in zip(rows, ref["data"]["rows"], strict=True)
        )
        or k == r.RESET
        and rows != ref["data"]["rows"]
    ):
        raise ValueError("Mismatched decisions")
    return doc


def checked(k, mode="tools", file=None):
    doc = read(file or marker(k, True))
    results = v.tool.trial.groups(doc, config(k, mode))
    old = read(marker(k))
    if (
        old["config"]["adapter"] != doc["config"]["adapter"]
        or old["config"]["model"]["model"] != doc["config"]["model"]
        or digest(old["data"]) != old["digest"]
    ):
        raise ValueError("Different weights between tasks")
    if k == r.RESET and v.tool.trial.replay(doc, "direct") != v.tool.trial.replay(
        read(v.marker(r.PAD, True)), "direct"
    ):
        raise ValueError("Failed search replay")
    return results


def run(k, kind):
    if kind not in ("scores", "tools"):
        raise ValueError("Unknown phase")
    dest = marker(k, kind == "tools")
    if dest.exists():
        return (checked if kind == "tools" else verified)(k)
    if kind == "tools":
        v.tool.trial.evaluate(k, kind, r.f.net.n.MODEL, dest, path(k), config, checked)
    else:
        cfg = config(k, kind)
        data = t.f.p.execute(v.v.earlier.rows() + t.challenge(), path(k), False, dest)
        m.save(dest, cfg, data, lambda tmp: verified(k, tmp))
        print("Verified isolated scores", k, len(data["rows"]), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "isolated-build",
        DONE,
        ("./torch-run", "dense_additive_trial.py", "build"),
        (r.DONE,),
    )
    prev = DONE
    for kind in ("scores", "tools"):
        for k in ORDER:
            dest = marker(k, kind == "tools")
            yield Work(
                "isolated-" + kind + "-" + k,
                dest,
                (*r.f.net.n.job().command[:-1], "dense_additive_trial.py", k, kind),
                (prev, t.marker(r.RESET), v.marker(r.RESET, True)),
            )
            prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            build()
        else:
            run(*sys.argv[1:])
