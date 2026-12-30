"""Matched final projection updates from the same teacher before and after work."""

import math
import sys
from pathlib import Path

import dense_live_guard as guard
import dense_thought_target as h
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, s, p, m = h.t, h.s, h.t.p, h.study
net, prior, student = p.net, guard.previous, h.c.fit.f
ROOT = h.ROOT / "student"
SEEN = ROOT / "inputs.json"
DONE = ROOT / "weights.json"
SEED = 375337
EARLY, LATE, PRE, POST, ANS, MIX = TARGETS = (
    "before",
    "after",
    "effect-before",
    "effect-after",
    "answers",
    "shuffled",
)
PROTECT = "protected"
ARMS = (*TARGETS, PROTECT)
SCALE = 3.0


def path(k, tools=False):
    if k not in ARMS:
        raise ValueError("Invalid thought edit")
    return ROOT / (k + ("-tools" if tools else "") + ".gguf")


def setup():
    return {
        "source": checksum(Path(__file__)),
        "model": net.config(student.BASE),
        "captures": read(student.SEEN)["digest"],
        "prompts": digest([q.prompt for q in t.panels()[t.FIT]]),
        "executable": checksum(net.n.EXE),
    }


def captured(file=SEEN):
    rec = m.load(file, setup())
    observed = read(student.marker(student.BASE))
    x = SEEN.with_suffix(".bin")
    if (
        digest(observed["data"]) != observed["digest"]
        or rec["rows"] != observed["data"]["rows"][: p.N]
        or len(rec["rows"]) != p.N
        or not 0 < rec["seconds"] < 1e6
        or x.stat().st_size != p.N * 2 * p.D * 4
        or checksum(x) != rec["sha256"]
    ):
        raise ValueError("Calibration failed to reproduce earlier student")
    return rec


def capture():
    if SEEN.is_file():
        return captured()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = setup()
    data = p.execute(t.panels()[t.FIT], None, True, SEEN)
    m.save(SEEN, cfg, data, captured)
    print("Verified training states", p.N, flush=True)


def config():
    return {
        "source": checksum(Path(__file__)),
        "solver": checksum(Path(guard.f.__file__)),
        "stack": checksum(Path(prior.__file__)),
        "before": read(t.marker(t.FIT))["digest"],
        "after": read(h.marker(h.TRAIN))["digest"],
        "student": read(SEEN)["digest"],
        "guard": read(guard.marker(guard.PAD))["digest"],
        "controller": checksum(prior.path(prior.RESET)),
        "rank": 1,
        "seed": SEED,
        "scale": SCALE,
        "ridge": p.RIDGE,
    }


def mask(rows, items):
    import numpy as np

    if len(items) != len(rows) or len(rows) % 4:
        raise ValueError("Mismatched examples")
    good = np.array(
        [
            bool(val in ("YES", "NO") and done and closed)
            for val, _, done, closed in rows
        ]
    )
    keep = good.reshape(-1, 4).all(axis=1).repeat(4)
    counts = {d: 0 for d in t.c.DOMAINS}
    for i in range(0, len(items), 4):
        if len({q.domain for q in items[i : i + 4]}) != 1:
            raise ValueError("Mixed group")
        if keep[i]:
            counts[items[i].domain] += 1
    if min(counts.values()) < 2 or sum(counts.values()) < 16:
        raise ValueError("Too few complete reasoning groups")
    return keep, counts


def targets(before, after, rows, keep):
    import numpy as np

    def pair(runs):
        if len(runs) != 2:
            raise ValueError("Expected two comparisons")
        full, removed = [
            np.asarray([z[k] for z in runs], dtype="d").mean(axis=0)[keep]
            for k in (s.OPEN, t.CORE)
        ]
        return full, guard.f.interaction(full - removed).ravel()

    if len(keep) != len(rows) or not np.all(keep.reshape(-1, 4) == keep[::4, None]):
        raise ValueError("Broken quartet mask")
    early, pre = pair(before)
    late, post = pair(after)
    ans = np.array([1.0 if r[0] == "YES" else -1.0 for r in rows])[keep]
    rng = np.random.default_rng(SEED)
    y = post.reshape(-1, 4)
    order = rng.permutation(len(y))
    shuffle = np.empty_like(y)
    shuffle[order] = y[np.roll(order, 1)] * rng.choice([-1, 1], size=(len(y), 1))
    if np.array_equal(shuffle, y):
        raise ValueError("No negative control")
    result = {}
    lengths = {}
    for k, v in zip(
        TARGETS, (early, late, pre, post, ans, shuffle.ravel()), strict=True
    ):
        rms = float(np.sqrt(np.mean(v**2)))
        if not 1e-8 < rms < 1e6:
            raise ValueError("Unidentified signal")
        lengths[k] = rms
        result[k] = v * (SCALE / rms)
    return result, lengths


def solve(x, active, base, goals):
    import numpy as np

    if (
        active.ndim != 2
        or len(active) >= active.shape[1]
        or x.shape != (len(base), active.shape[1])
        or set(goals) != set(TARGETS)
        or any(z.shape != (len(base),) for z in goals.values())
    ):
        raise ValueError("Wrong regression inputs")
    q = np.linalg.qr(active.T, mode="reduced")[0]
    z = x - (x @ q) @ q.T
    norm2 = float(np.sum(z * z) / len(z))
    if not 1e-12 < norm2 < math.inf:
        raise ValueError("Projection degenerate")
    target = np.column_stack([goals[k] for k in TARGETS]) - base[:, None]
    coef = z.T @ np.linalg.solve(z @ z.T + p.RIDGE * norm2 * np.eye(len(z)), target)
    if not np.isfinite(coef).all() or np.max(abs(active @ coef)) > 1e-6:
        raise ValueError("Unable to protect active histories")
    rounded = coef.astype("<f2")
    if not np.isfinite(rounded).all():
        raise ValueError("Invalid rounded factors")
    stats = {}
    for i, k in enumerate(TARGETS):
        w = rounded[:, i].astype("d")
        stats[k] = {
            "rmse": float(np.sqrt(np.mean((x @ w - target[:, i]) ** 2))),
            "guard": float(np.max(abs(active @ w))),
        }
    return {k: rounded[:, i].copy() for i, k in enumerate(TARGETS)}, stats


def output(rows, n):
    import numpy as np

    if (
        rows.ndim != 2
        or not 2 <= n <= len(rows) < rows.shape[1]
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Invalid output constraints")
    directions = []
    for matrix in (rows[:n], rows):
        target = np.zeros(len(matrix))
        target[:2] = [0.5, -0.5]
        w = matrix.T @ np.linalg.solve(matrix @ matrix.T, target)
        if not np.allclose(matrix @ w, target, atol=1e-7):
            raise ValueError("Infeasible token constraints")
        directions.append((w[:, None] / 8).astype("<f2"))
    return directions


def directions(gg, history):
    import numpy as np

    ids = list(net.a.IDS)
    n = len(ids)
    ids += sorted({z[1] for z in history[:512]} - set(ids))
    if len(history) != 768 or len(ids) == n:
        raise ValueError("Incomplete tool training rows")
    reader = gg.GGUFReader(str(net.n.MODEL))
    tables = {v.name: v for v in reader.tensors}
    emb = tables[net.a.d.bits.VOCAB]
    matrix = gg.dequantize(emb.data.reshape(131072, -1)[ids], emb.tensor_type).astype(
        "d"
    )
    matrix *= tables["output_norm.weight"].data.ravel()
    ordinary, protected = output(matrix, n)
    if not np.array_equal(ordinary, (p.direction(gg)[:, None] / 8).astype("<f2")):
        raise ValueError("Original direction changed")
    meta = {"tokens": len(ids) - n}
    for name, w in (("ordinary", ordinary), ("protected", protected)):
        v = matrix @ w.ravel().astype("d") * 8
        if abs((v[0] - v[1]) - 1) > 0.001:
            raise ValueError("Answer scale changed after export")
        meta[name] = float(np.max(abs(v[n:])))
    return ordinary, protected, meta


def checked(file=DONE):
    data = m.load(file, config())
    files = data["files"]
    if (
        set(files) != set(ARMS)
        or set(data["lengths"]) != set(TARGETS)
        or set(data["counts"]) != set(t.c.DOMAINS)
        or min(data["counts"].values()) < 2
        or not 16 <= sum(data["counts"].values()) <= p.N // 4
        or any(not 1e-8 < z < 1e6 for z in data["lengths"].values())
        or not all(0 <= data["output"][k] < 1 for k in ("ordinary", "protected"))
    ):
        raise ValueError("Bad thought calibration")
    for label, tools in (("solo", False), ("tools", True)):
        if len({z[label]["bytes"] for z in files.values()}) != 1 or len(
            {z[label]["sha256"] for z in files.values()}
        ) != len(ARMS):
            raise ValueError("Unmatched files")
        for k, z in files.items():
            src = path(k, tools)
            if (
                not 0 <= z["guard"] < 1
                or not 0 <= z["rmse"] < 100
                or src.stat().st_size != z[label]["bytes"]
                or checksum(src) != z[label]["sha256"]
                or not tools
                and z[label]["params"] != p.D * 2
            ):
                raise ValueError("Changed thought adapter")
    return data


def fit():
    if DONE.exists():
        return checked()
    import numpy as np

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    cfg = config()
    immediate = t.panels()
    before = t.checked(t.config(immediate), immediate, t.FIT)
    later = h.checked(h.config(), h.TRAIN)
    items = immediate[t.FIT]
    if digest([q.prompt for q in items]) != later["prompts"]:
        raise ValueError("Different teacher prompts")
    keep, counts = mask(later["rows"], items)
    goals, lengths = targets(before["runs"], later["runs"], later["rows"], keep)
    data = captured()
    raw = (
        np.fromfile(SEEN.with_suffix(".bin"), dtype="<f4")
        .reshape(p.N, 2 * p.D)
        .astype("d")
    )
    x = raw[:, : p.D] / np.sqrt(
        np.mean(raw[:, p.D :] ** 2, axis=1, keepdims=True) + 1e-5
    )
    base = np.array([v[0] - v[1] for _, _, v in data["rows"]])
    guard_data = guard.observed(guard.PAD)
    active = guard.features(guard.PAD)[0][:512]
    weights, info = solve(x[keep], active, base[keep], goals)
    gg = bit_tensors.library()
    ordinary, protected, meta = directions(gg, guard_data["rows"])
    original = load(gg, prior.path(prior.RESET))
    saved = {}
    for k in ARMS:
        source = POST if k == PROTECT else k
        mats = {
            prior.A: weights[source][None, :],
            prior.B: protected if k == PROTECT else ordinary,
        }
        record = {**info[source]}
        for label, tools, values in (
            ("solo", False, mats),
            ("tools", True, prior.merge(original, mats)),
        ):
            file = path(k, tools)
            save_adapter(gg, file, values, len(values))
            record[label] = {
                "sha256": checksum(file),
                "bytes": file.stat().st_size,
                "params": sum(z.size for z in values.values()),
            }
        saved[k] = record
    m.save(
        DONE,
        cfg,
        {"files": saved, "lengths": lengths, "counts": counts, "output": meta},
        checked,
    )
    print("Verified thought fits", len(ARMS), sum(keep), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "thought-student-states",
        SEEN,
        (*net.n.job().command[:-1], "dense_thought_fit.py", "capture"),
        (student.marker(student.RESET),),
    )
    yield Work(
        "thought-transfer",
        DONE,
        ("./torch-run", "dense_thought_fit.py", "fit"),
        (SEEN, h.DONE, guard.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"capture": capture, "fit": fit}[sys.argv[1]]()
