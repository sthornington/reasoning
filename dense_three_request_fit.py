"""Change a date projection and the decision to continue copying a name independently."""

import math
from pathlib import Path

import dense_three_action_fit as action
import dense_three_presence_split as prior
import dense_three_request_trace as trace
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
cross, t = trace.cross, trace.t
parent = cross.fit
tr = parent.trace
ROOT = trace.data.ROOT / "fit"
READY = ROOT / "weights.json"
BASE, RESET = parent.BOTH, parent.RESET
MONTH, LENGTH, COMBINED, WRONG, IMPORT = EDITS = (
    "date",
    "length",
    "combined",
    "rotated",
    "imported",
)
ORDER = (BASE, *EDITS, RESET)
COPY = (14, 18, 22)
PENALTY = 1e-5
RIDGE = 0.01


def path(arm):
    if arm in (BASE, RESET):
        return parent.path(BASE)
    if arm not in EDITS:
        raise ValueError("Unknown request edit")
    return ROOT / (arm + ".bin")


def config():
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(action.SCRIPT),
        "parent": parent.checked()["files"][BASE],
        "old_date": prior.files()[prior.MONTH],
        "trace": read(trace.READY)["digest"],
        "guard": read(tr.marker(tr.CUT))["digest"],
        "penalty": PENALTY,
        "ridge": RIDGE,
    }


def splice(raw, key, continuation):
    _, offset, stride = parent.e.refit.boundaries(raw)
    start = prior.e.offset(2)
    if (
        len(key) != 4 * trace.W
        or len(continuation) != len(COPY) * stride
        or start + len(key) > offset
    ):
        raise ValueError("Invalid request rows")
    out = bytearray(raw)
    out[start : start + len(key)] = key
    for i, j in enumerate(COPY):
        base = offset + j * stride
        out[base : base + stride] = continuation[i * stride : (i + 1) * stride]
    return bytes(out)


def sections(raw):
    _, offset, stride = parent.e.refit.boundaries(raw)
    start = prior.e.offset(2)
    return raw[start : start + trace.W * 4], b"".join(
        raw[offset + i * stride : offset + (i + 1) * stride] for i in COPY
    )


def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    files = doc["files"]
    if (
        set(files) != set(EDITS)
        or len(set(files.values()) | {cfg["parent"]}) != len(ORDER) - 1
        or set(doc["results"]) != set(ORDER[:-1])
    ):
        raise ValueError("Missing or duplicate request edit")
    raw = path(BASE).read_bytes()
    k0, c0 = sections(raw)
    k1 = sections(path(MONTH).read_bytes())[0]
    c1 = sections(path(LENGTH).read_bytes())[1]
    imported = sections(prior.path(prior.MONTH).read_bytes())[0]
    expected = {
        MONTH: (k1, c0),
        LENGTH: (k0, c1),
        COMBINED: (k1, c1),
        IMPORT: (imported, c0),
        WRONG: sections(path(WRONG).read_bytes()),
    }
    for arm, sha in files.items():
        if checksum(path(arm)) != sha or path(arm).read_bytes() != splice(
            raw, *expected[arm]
        ):
            raise ValueError("Unexpected change outside intended rows")
    for norm, drift, common, dates, triples, names, copy2, copy3, stop in doc[
        "results"
    ].values():
        if (
            not all(math.isfinite(v) and v >= 0 for v in (norm, drift, common))
            or max(drift, common) > 1e-4
            or not 0 <= triples * 3 <= dates <= 432
            or not (0 <= copy2 <= 288 and 0 <= copy3 <= 144 and 0 <= stop <= 432)
            or names != copy2 + copy3 + stop
        ):
            raise ValueError("Invalid development measurements")
    return doc


def select(x, y, old):
    """Fit a score correction anchored to the existing key on six candidate positions."""
    import numpy as np
    from scipy.optimize import minimize

    n, k, d = x.shape
    if k != 6 or y.shape != (n,) or not np.all((0 <= y) & (y < 3)) or old.shape != (d,):
        raise ValueError("Unknown selection target")
    a = x.reshape(-1, d)
    idx = np.arange(n)

    def objective(w):
        scores = (a @ (old + w)).reshape(n, k)
        scores -= scores.max(axis=1, keepdims=True)
        p = np.exp(scores)
        z = p.sum(axis=1)
        loss = np.mean(np.log(z) - scores[idx, y]) + PENALTY * (w @ w) / 2
        p /= z[:, None]
        p[idx, y] -= 1
        return loss, p.ravel() @ a / n + PENALTY * w

    opt = minimize(
        objective,
        np.zeros(d),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 65, "gtol": 1e-6},
    )
    if not np.isfinite(opt.x).all() or not opt.fun < objective(np.zeros(d))[0]:
        raise ValueError("Failed to learn date correction")
    return old + opt.x


def arrays():
    import numpy as np

    raw = path(BASE).read_bytes()
    key = np.frombuffer(sections(raw)[0], dtype="<f4").astype(float)
    _, offset, _ = parent.e.refit.boundaries(raw)
    rows = (
        np.frombuffer(raw, offset=offset, dtype="<f4").reshape(25, tr.D).T.astype(float)
    )
    a = (
        np.fromfile(trace.checked(), dtype="<f4", count=trace.N * (6 * trace.W + 6))
        .reshape(trace.N, -1)
        .astype(float)
    )
    web = np.array([seq[0] == 1 for seq, *_ in trace.records()])
    y = np.array([v for _, v, *_ in trace.records()])
    months = a[web, :-6].reshape(-1, 6, trace.W)
    names = a[~web, : tr.D]
    for x in (months, names):
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
    if not (
        np.allclose(a[web, -6:], months @ key, atol=1e-6, rtol=1e-6)
        and np.allclose(
            a[~web, -6:], names @ rows[:, [4, *COPY, 6, 24]], atol=1e-6, rtol=1e-6
        )
    ):
        raise ValueError("Failed to reconstruct the recorded decisions")
    labels = np.array(parent.e.labels(parent.e.data.checked()))
    guard = parent.features(tr.CUT)[~np.isin(labels, COPY[:2])]
    if guard.shape != (5160, tr.D):
        raise ValueError("Wrong protection set")
    return key, rows, months, y[web], names, y[~web], guard


def extensions(x, y, old, guard):
    import numpy as np

    free = action.protected(x, guard)
    # Exchange stop and continuation labels at each of the first two positions.
    step = np.array([j for s, _, _, j in trace.records() if s[0] == 0])
    wrong = np.where(y != 22, 22, np.choose(step - 1, [14, 18, 22]))
    targets = [action.center(np.eye(25)[v][:, COPY] - x @ old) for v in (y, wrong)]
    delta = parent.e.e.projection(free, np.column_stack(targets), RIDGE)
    return [old + d for d in np.hsplit(delta, 2)]


def measure(archive, source):
    import numpy as np

    key, rows, months, y, names, want, guard = source
    k, c = sections(archive)
    w = np.frombuffer(k, dtype="<f4").astype(float)
    u = np.frombuffer(c, dtype="<f4").reshape(3, tr.D).T.astype(float)
    diff = u - rows[:, COPY]
    dates = (months @ w).argmax(1) == y
    scores = names @ rows
    scores[:, COPY] = names @ u
    slots = scores[:, :23]
    hits = (
        (slots.argmax(1) == want)
        & (slots.max(1) >= cross.THRESHOLD)
        & (scores[:, 24] >= cross.ACTIVE)
    )
    return [
        math.hypot(np.linalg.norm(w - key), np.linalg.norm(diff)),
        float(np.max(abs(guard @ diff))),
        float(np.max(abs(diff.sum(axis=1)))),
        int(dates.sum()),
        int(dates.reshape(-1, 3).all(1).sum()),
        int(hits.sum()),
        *(int(hits[want == j].sum()) for j in COPY),
    ]


def run():
    if READY.is_file():
        return checked()
    cfg = config()
    source = arrays()
    k, rows, months, y, names, want, guard = source
    raw = path(BASE).read_bytes()
    k0, c0 = sections(raw)
    month = select(months, y, k).astype("<f4").tobytes()
    rotated = select(months, (y + 1) % 3, k).astype("<f4").tobytes()
    copy, wrong = (
        v.T.astype("<f4").tobytes()
        for v in extensions(names, want, rows[:, COPY], guard)
    )
    imported = sections(prior.path(prior.MONTH).read_bytes())[0]
    pairs = [(month, c0), (k0, copy), (month, copy), (rotated, wrong), (imported, c0)]
    ROOT.mkdir(exist_ok=True, parents=True)
    files = {}
    results = {BASE: measure(raw, source)}
    for arm, pair in zip(EDITS, pairs, strict=True):
        p = path(arm)
        p.write_bytes(splice(raw, *pair))
        results[arm] = measure(p.read_bytes(), source)
        print("Verified stored request edit", arm, results[arm], flush=True)
        files[arm] = checksum(p)
    t.j.c.save(READY, cfg, {"files": files, "results": results}, checked)


def job():
    from campaign import Work

    return Work(
        "compact-request-fit",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--compact-request-fit",
        ),
        (trace.READY, prior.READY, parent.READY, tr.marker(tr.CUT)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
