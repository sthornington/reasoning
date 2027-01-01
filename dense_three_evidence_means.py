"""Recover signed evidence changes while removing question-specific offsets."""

import array
import math
import sys
from dataclasses import replace
from pathlib import Path

import dense_three_evidence_trial as old
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
a = old.axes
d = a.depth
ROOT = old.ROOT / "means"
SEED = 670844
BASE, PROJECT, SHAM, RAW, TEACHER, RESET = ORDER = (
    old.LABEL,
    "project",
    "shuffled",
    "differences",
    "teacher",
    old.RESET,
)
EDITS = ORDER[1:-1]
SIZE = 2 * (d.D + 1) * 4
PANEL = old.PANEL


def marker(c):
    if c not in a.CUTS:
        raise ValueError("Unknown deployment")
    return ROOT / (c + ".json")


def head(c, m):
    if m not in ORDER:
        raise ValueError("Unknown evidence rows")
    if m in (BASE, RESET):
        return old.head(c, BASE)
    return ROOT / (c + "-" + m + ".head")


def config(c):
    old.checked(c)
    return {
        "script": checksum(SCRIPT),
        "seed": SEED,
        "deployment": read(old.marker(c))["digest"],
        "prior": checksum(old.SCRIPT),
        "input": read(d.marker(c))["digest"],
        "training": read(a.coach.SOFT)["digest"],
        "sites": old.SITES,
        "ridge": a.RIDGE,
    }


def groups(x, shuffle=False):
    import numpy as np

    if x.ndim != 2 or len(x) % 8 or not len(x):
        raise ValueError("Not a factorial sample")
    cube = x.reshape(-1, 8, x.shape[1])
    if not shuffle:
        return cube
    rng = np.random.default_rng(SEED)
    idx = np.stack([rng.permutation(len(cube)) for _ in range(8)]).T
    return cube[idx, np.arange(8)]


def remove(x, centers):
    import numpy as np

    if centers.ndim != 2 or centers.shape[1] != x.shape[1] or len(centers) < 2:
        raise ValueError("Incompatible calibration")
    _, values, vt = np.linalg.svd(centers - centers.mean(axis=0), full_matrices=False)
    if np.sum(values > 1e-9 * values[0]) != len(centers) - 1:
        raise ValueError("Wrong number of mean directions")
    axes = vt[:-1]
    return x - (x @ axes.T) @ axes


def learn(x, y):
    import numpy as np

    if y.shape != (len(x), 2) or not np.allclose(groups(y).mean(1), 0):
        raise ValueError("Unbalanced targets")
    means = x.mean(axis=0)
    cube = groups(x)
    delta = (cube - cube.mean(axis=1, keepdims=True)).reshape(x.shape)
    result = {}
    for name in (RAW, PROJECT, SHAM):
        centers = groups(x, name == SHAM).mean(axis=1)
        design = delta if name == RAW else remove(delta, centers)
        fitted = a.estimate(design, y)
        for m, coeff in [(name, fitted[0])] + (
            [(TEACHER, fitted[1])] if name == PROJECT else []
        ):
            coeff = coeff.copy()
            coeff[-1] = -means @ coeff[:-1].astype(float)
            if name != RAW and abs(centers @ coeff[:-1] + coeff[-1]).max() > 2e-5:
                raise ValueError("Removed offset returned after serialization")
            result[m] = coeff
    return result


def diagnostics(scores, k):
    import numpy as np

    y = a.signs(len(scores))[:, k].reshape(-1, 8)
    z = scores.reshape(-1, 8)
    mean = z.mean(1, keepdims=True)
    return [
        *a.metric(scores, k),
        int((((z - mean) > 0) == (y > 0)).sum()),
        float(np.median(abs(mean))),
        float(np.median((z * y).mean(axis=1))),
        float(np.median(abs(z[:, 1::2] - z[:, ::2]))),
    ]


def checked(c, file=None):
    doc = a.STORE.load(file or marker(c), config(c))
    parent = head(c, BASE).read_bytes()
    if (
        set(doc["rows"]) != set(ORDER[:-1])
        or len({v["sha"] for v in doc["rows"].values()}) != len(ORDER) - 1
    ):
        raise ValueError("Incomplete or duplicate writes")
    for m, v in doc["rows"].items():
        p = head(c, m)
        raw = p.read_bytes()
        if (
            checksum(p) != v["sha"]
            or len(raw) != len(parent)
            or raw[:-SIZE] != parent[:-SIZE]
            or not all(map(math.isfinite, array.array("f", raw[-SIZE:])))
        ):
            raise ValueError("Changed deployment")
        if len(v["axes"]) != 2 or len(v["results"]) != 2:
            raise ValueError("Missing diagnostics")
        for r in v["axes"]:
            a.ensure_bounds(r[:4], [768, 384, 384, 768])
            if len(r) != 7 or not all(map(math.isfinite, r)) or min(r[4], r[6]) < 0:
                raise ValueError("Bad offsets")
        for r in v["results"]:
            a.ensure_bounds(r, [192, 96, 96, 384, 288, 288, 48, 384, 384])
    src = a.checked(c)
    ref = doc["rows"][BASE]
    if ref["results"] != src["results"][a.LABEL] or any(
        ref["axes"][k][:3] != src["held"][j][k] for k, j in enumerate(old.SITES)
    ):
        raise ValueError("Earlier labels did not repeat")
    return doc


def train(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    raw = np.memmap(d.checked(c), mode="r", dtype="<f4", shape=(d.N, d.STRIDE // 4))
    y = a.targets(np.array([v[2:] for v in a.coach.checked(True)]))
    learned = []
    held = []
    for k, j in enumerate(old.SITES):
        x = a.normalized(raw, j)
        learned.append(learn(x[: d.TRAIN], y[:, [k, k + 3]]))
        held.append(x[d.TRAIN :].copy())
    ROOT.mkdir(parents=True, exist_ok=True)
    prefix = head(c, BASE).read_bytes()[:-SIZE]
    out = {}
    for m in ORDER[:-1]:
        p = head(c, m)
        if m != BASE:
            rows = np.stack([v[m] for v in learned]).astype("<f4")
            p.write_bytes(prefix + rows.tobytes())
        coefficients = np.frombuffer(p.read_bytes()[-SIZE:], dtype="<f4").reshape(2, -1)
        pred = np.column_stack(
            [a.project(v, coefficients[[k]])[:, 0] for k, v in enumerate(held)]
        )
        out[m] = {
            "sha": checksum(p),
            "axes": [diagnostics(pred[:, k], k) for k in range(2)],
            "results": a.evaluate(pred),
        }
        print("Verified rows", c, m, out[m]["axes"], out[m]["results"], flush=True)
    if cfg != config(c):
        raise ValueError("Inputs changed")
    a.STORE.save(marker(c), cfg, {"rows": out}, lambda p: checked(c, p))


study = isolated(old)
study.ROOT, study.SCRIPT = ROOT, SCRIPT
study.ORDER, study.EDITS, study.BASE, study.RESET = ORDER, EDITS, BASE, RESET
study.marker, study.checked, study.head = marker, checked, head
model = study.model
model.head, model.marker, model.checked = head, marker, checked
model.ORDER, model.EDITS, model.BASE, model.BOTH = ORDER, EDITS, BASE, PROJECT
model.old.ROUTE = BASE
trial, sessions = study.trial, study.sessions
trial.SCRIPT = trial.trial.SCRIPT = sessions.SCRIPT = sessions.engine.SCRIPT = (
    sessions.test.SCRIPT
) = SCRIPT
trial.trial.ROOT, sessions.engine.ROOT, sessions.test.ROOT = (
    ROOT / "replies",
    ROOT / "sessions",
    ROOT / "guards",
)
sessions.engine.ORDER = sessions.COMPARE = ORDER
sessions.parent = old.sessions.engine


def verify(c):
    checked(c)
    z = trial.stage(c)
    first = z.checked(PANEL, BASE)
    if first[:2] != old.trial.stage(c).checked(PANEL, BASE)[:2] or any(
        z.checked(PANEL, m)[1] != first[1] for m in ORDER
    ):
        raise ValueError("Baseline or comparison drift")
    study.validate({m: z.checked(PANEL, m)[0] for m in ORDER})


study.verify = trial.verify = verify


def logic(c, p):
    checked(c)
    z = sessions.test.stage(c, p)
    before = z.checked(p, BASE)[:2]
    if (
        before != old.sessions.test.stage(c, p).checked(p, BASE)[:2]
        or before != z.checked(p, RESET)[:2]
        or any(z.checked(p, m)[1] != before[1] for m in EDITS)
    ):
        raise ValueError("Changed unaided control")


sessions.verify_logic = logic


def jobs(c):
    from campaign import Work

    yield Work(
        "evidence-means-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--evidence-means", c),
        (old.marker(c), d.marker(c)),
    )
    for j in list(study.jobs(c))[1:]:
        if "-reply-" in j.key:
            parent = old.trial.marker(c)
        elif "-session-" in j.key:
            parent = old.sessions.engine.marker(c)
        else:
            parent = old.sessions.test.marker(c, j.command[-1])
        yield replace(
            j,
            key=j.key.replace("evidence-reader-", "evidence-means-"),
            requires=(*j.requires, parent),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, *args = sys.argv[1:]
        if not args:
            train(c)
        elif args[0] == "reply":
            trial.run(c, args[1])
        elif args[0] in sessions.logic.PANELS:
            sessions.independent(c, args[0])
        else:
            sessions.run(c, args[0])
