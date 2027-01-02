"""Separate correcting an exit bias from learning the conditional sign of the signal."""

import math
import sys
from functools import cache
from pathlib import Path

import dense_reasoning_rule_trace as t
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
m, b, g, c = t.m, t.b, t.g, t.c
p, f, e, r = m.p, m.f, m.e, m.r
MAIN, N, digest, patch = m.MAIN, m.N, m.digest, m.patch
ROOT = t.ROOT / "weights"
DONE = ROOT / "updates.json"
FIT, BIAS, CONTROL = ARMS = ("assignment", "recenter", "misassigned")
GAIN = 5.0
TARGET = 2.5
SEED = 271428
DAMP = 0.025
EPS = 1e-5


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown rule fit")
    return ROOT / (arm + ".xor.z")


@cache
def config():
    t.checked()
    return {
        "script": checksum(SCRIPT),
        "capture": read(t.DONE)["digest"],
        "edits": read(m.DONE)["digest"],
        "parent": t.PARENT,
        "arms": list(ARMS),
        "gain": GAIN,
        "target": TARGET,
        "seed": SEED,
        "damping": DAMP,
    }


def checked(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    parent = m.checked()
    if (
        set(data) != {"source", "offset", "edits", "initial"}
        or data["source"] != parent["source"]
        or data["offset"] != parent["offset"]
        or set(data["edits"]) != set(ARMS)
    ):
        raise ValueError("Unknown weight edit")
    for arm, v in data["edits"].items():
        if (
            set(v) != {"patch", "tensor", "moved", "norm", "change", "after"}
            or v["patch"] != checksum(path(arm))
            or len(v["tensor"]) != 64
            or not 0 < v["moved"] <= p.W * m.r.ACTIVE
            or not 0 < v["norm"] < 100
            or not 0 < v["change"] < 100
        ):
            raise ValueError("Unknown patch")
    for stats in (data["initial"], *(a["after"] for a in data["edits"].values())):
        if len(stats) != 4 or any(
            len(z) != 4
            or not all(map(math.isfinite, z))
            or any(type(n) != int or not 0 <= n <= 24 for n in z[2:])
            for z in stats
        ):
            raise ValueError("Wrong margin measurement")
    return data


def split(values):
    if len(values) != t.N:
        raise ValueError("Expected paired game rows")
    return (values[::2] + values[1::2]) * 0.5, (values[::2] - values[1::2]) * 0.5


def metrics(gap, sign):
    import numpy as np

    center, diff = split(gap)
    signal = diff * sign
    return [
        [
            float(u.mean()),
            float(v.mean()),
            int((v > 0).sum()),
            int((v > np.abs(u)).sum()),
        ]
        for u, v in zip(center.reshape(4, 24), signal.reshape(4, 24), strict=True)
    ]


def corrections(x, gap, sign, guard, axis):
    """Hold ordinary outputs near the parent. Fit signal differences separately."""
    import numpy as np

    average, delta = split(x)
    center, variation = split(gap)
    if (
        sign.shape != variation.shape
        or not np.isin(sign, (-1, 1)).all()
        or not all(np.isfinite(v).all() for v in (x, gap, guard, axis))
    ):
        raise ValueError("Invalid correction data")
    # Use identical X and identical desired center for all three fits. The
    # response to the signal is frozen as a target in the center-only fit.
    gram = average.T @ average + GAIN**2 * (delta.T @ delta) + DAMP * (guard.T @ guard)
    power = gram.diagonal().copy()
    gram[np.diag_indices_from(gram)] += DAMP * (power + power.mean())
    weights = np.array([1.0] * 12 + [-1.0] * 12)
    rng = np.random.default_rng(SEED)
    shuffled = np.concatenate([rng.permutation(weights) for _ in range(4)])
    targets = np.stack([-center, center * 0, center * 0], axis=1)
    changed = np.stack(
        [
            variation * 0,
            TARGET * sign - variation,
            TARGET * sign * shuffled - variation,
        ],
        axis=1,
    )
    rhs = average.T @ targets + GAIN**2 * (delta.T @ changed)
    bias, move, sham = np.linalg.solve(gram, rhs).T
    common = f.limit(np.outer(axis, bias))
    addition = f.limit(np.outer(axis, move))
    placebo = np.outer(axis, sham)
    if not np.linalg.norm(placebo) > 0:
        raise ValueError("Empty comparison")
    placebo *= np.linalg.norm(addition) / np.linalg.norm(placebo)
    return {FIT: common + addition, BIAS: common, CONTROL: common + placebo}


def train_inputs(ids):
    import numpy as np

    rows = t.requests()
    table = c.config()["vocab"]
    left, right = (table.index(v[1]) for v in rows[:2])
    sign = np.asarray([1 if v == rows[0][1] else -1 for _, v in rows[::2]])
    if not np.array_equal(sign, np.repeat([1, -1, 1, -1], 24)) or any(
        a[1] == z[1] for a, z in zip(rows[::2], rows[1::2], strict=True)
    ):
        raise ValueError("Unexpected permutation")
    history, rms, basis, *_ = m.d.readout()
    raw = np.fromfile(t.DATA, dtype="<f4").reshape(t.N, c.width())
    x = raw[:, : m.r.WIDTH]
    h = raw[:, m.r.WIDTH : m.r.WIDTH + p.W].astype(np.float64)
    z = raw[:, m.r.WIDTH + p.W : m.r.WIDTH + p.W + len(table)]
    scale = np.sqrt(np.mean(h * h, axis=1) + EPS)
    gap = z[:, left].astype(np.float64) - z[:, right]
    if not np.isfinite(raw).all() or np.linalg.norm(
        (h @ basis.T) / scale[:, None] - z
    ) > 0.05 * np.linalg.norm(z):
        raise ValueError("Different token readout")
    index = {tuple(row): i for i, row in enumerate(c.t.ids_checked())}
    if not np.array_equal(x[:48], history[[index[tuple(k)] for k, _ in rows[:48]]]):
        raise ValueError("Upstream values drifted")
    desired = np.zeros((1, len(table)))
    desired[0, left], desired[0, right] = 0.5, -0.5
    axis = f.project(basis, desired)[:, 0]
    direction = basis[left] - basis[right]
    if not np.isclose(axis @ direction, 1):
        raise ValueError("Bad exit direction")
    return (
        x[:, ids] / scale[:, None],
        gap,
        sign,
        history[:, ids] / rms[:, None],
        axis,
        np.concatenate([x[:, ids], history[:, ids]]),
        direction,
    )


def fit():
    import numpy as np

    if DONE.exists():
        return checked()
    cfg = config()
    ROOT.mkdir(exist_ok=True, parents=True)
    parent = m.checked()
    target = p.read_tensor(MAIN)
    data = target.data.reshape(p.W, -1, p.q6.SIZE)
    ids = np.asarray(parent["ids"][m.RANKS[0]])
    if digest(data) != parent["source"] or target.data_offset != parent["offset"]:
        raise ValueError("Different GGUF")
    codes, scales = p.q6.extract(data)
    packed = patch(data.tobytes(), m.path(t.PARENT).read_bytes())
    if digest(packed) != parent["edits"][t.PARENT]["tensor"]:
        raise ValueError("Changed parent")
    edited, step = p.q6.extract(
        np.frombuffer(packed, dtype=np.uint8).reshape(data.shape)
    )
    keep = np.ones(m.r.WIDTH, dtype=bool)
    keep[ids] = False
    if not np.array_equal(step, scales) or not np.array_equal(
        edited[:, keep], codes[:, keep]
    ):
        raise ValueError("Parent altered other columns")
    previous = (edited[:, ids] - codes[:, ids]) * step[:, ids // 16]
    x, gap, sign, guard, axis, combined, direction = train_inputs(ids)
    deltas = corrections(x, gap, sign, guard, axis)
    doc = {
        "source": parent["source"],
        "offset": parent["offset"],
        "initial": metrics(gap, sign),
        "edits": {},
    }
    writer = isolated(m)
    writer.path = path
    for name, delta in deltas.items():
        change, result = writer.write_patch(
            name, data, codes, scales, ids, combined, previous + delta
        )
        update = change - previous
        result.update(
            change=float(np.linalg.norm(update)),
            after=metrics(gap + x @ (update.T @ direction), sign),
        )
        doc["edits"][name] = result
        print(
            name,
            "training pairs",
            [v[-1] for v in result["after"]],
            "norm",
            result["change"],
            flush=True,
        )
    b.ref.STORE.save(DONE, cfg, doc, checked)
    return checked()


@cache
def runtime():
    unit = isolated(e)
    unit.ROOT = ROOT / "general"
    unit.ARMS = ARMS
    unit.pack = sys.modules[__name__]
    return unit


@cache
def gameplay():
    unit = isolated(g)
    unit.ROOT = ROOT / "games"
    unit.ARMS = ARMS
    unit.m = sys.modules[__name__]
    local = unit.checked
    unit.checked = lambda k, file=None: (
        g.checked(k, file) if k == g.BASE else local(k, file)
    )
    return unit


def jobs():
    from campaign import Work

    yield Work("reasoning-rule-fit", DONE, ("bash", "run-reasoning-rule"), (t.DONE,))
    for arm in ARMS:
        deps = [DONE]
        for panel in e.test.PANELS:
            marker = runtime().marker(arm, panel)
            yield Work(
                "reasoning-rule-" + arm + "-" + panel,
                marker,
                ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, arm, panel),
                (*deps, m.runtime().marker(t.PARENT, panel)),
            )
            deps.append(marker)
        yield Work(
            "reasoning-rule-" + arm + "-game",
            gameplay().marker(arm),
            ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, arm, "game"),
            (*deps, g.marker(g.BASE), g.marker(t.PARENT)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            fit()
        else:
            _, arm, stage = sys.argv
            if stage == "game":
                gameplay().run(arm)
            else:
                runtime().run(arm, stage)
            print("Verified rule treatment", arm, stage)
