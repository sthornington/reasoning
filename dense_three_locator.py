"""Refit evidence locations, then separate card, comparison and exchanged-position edits."""

import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_locator_capture as capture
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = capture.ROOT / "fit"
d = capture.direction
f, diag = d.f, d.diag
BASE, CARD, VALUES, BOTH, SWAP, RESET = ORDER = (
    "direction",
    "card",
    "values",
    "joint",
    "exchange",
    "rollback",
)
EDITS = ORDER[1:-1]
FIELDS = (0, 3, 4)
STRIDE = capture.STRIDE
START = 11280 + f.source.HEADER.size


def marker(c):
    if c not in f.cap.CUTS:
        raise ValueError("Unknown cut")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown pointer intervention")
    if a in (BASE, RESET):
        return d.head(c, d.FIT)
    return ROOT / (c + "-" + a + ".head")


def config(c):
    d.checked(c)
    return {
        "fit": checksum(SCRIPT),
        "capture": read(capture.marker(c))["digest"],
        "method": checksum(f.source.SCRIPT),
        "solver": checksum(f.source.f.SCRIPT),
        "source": checksum(head(c, BASE)),
        "parent": checksum(d.SCRIPT),
    }


def field(i):
    return slice(START + i * STRIDE, START + (i + 1) * STRIDE)


def install(source, keys):
    if (
        len(source) != f.LENGTH + 8 + 9 * STRIDE
        or len(keys) != 3
        or any(len(k) != STRIDE for k in keys)
        or START + 7 * STRIDE != f.OFFSET
    ):
        raise ValueError("Incompatible pointer payload")
    out = {}
    for arm in EDITS:
        revised = bytearray(source)
        if arm != VALUES:
            revised[field(0)] = keys[0]
        if arm != CARD:
            revised[field(3)], revised[field(4)] = (
                keys[1:] if arm != SWAP else keys[:0:-1]
            )
        out[arm] = bytes(revised)
    return out


def learn(x, y, n):
    if len(x) != capture.N or len(y) != capture.N or len(n) != capture.N:
        raise ValueError("Incomplete location features")
    stop = capture.TRAIN
    return [
        f.source.f.optimize(x[:stop], y[:stop, j], n[:stop]).tobytes() for j in range(3)
    ]


def metrics(x, y, n, raw):
    import numpy as np

    weights = np.array([np.frombuffer(raw[field(k)], dtype="<f4") for k in FIELDS])
    scores = x @ weights.T
    scores[np.arange(x.shape[1])[None, :] >= n[:, None]] = -np.inf
    right = scores.argmax(axis=1) == y
    return [*(int(v) for v in right.sum(axis=0)), int(right.all(axis=1).sum())]


def checked(c, file=None):
    cfg = config(c)
    doc = f.STORE.load(file or marker(c), cfg)
    revised = head(c, BOTH).read_bytes()
    edits = install(head(c, BASE).read_bytes(), [revised[field(i)] for i in FIELDS])
    if (
        set(doc["files"]) != set(EDITS)
        or len(set(doc["files"].values()) | {cfg["source"]}) != 5
        or set(doc["held"]) != set(ORDER[:-1])
    ):
        raise ValueError("Duplicate or missing key treatment")
    for a, v in edits.items():
        if head(c, a).read_bytes() != v or checksum(head(c, a)) != doc["files"][a]:
            raise ValueError("Incorrect location weights")
    for values in doc["held"].values():
        if (
            len(values) != 4
            or not all(0 <= v <= capture.N - capture.TRAIN for v in values)
            or values[-1] > min(values[:3])
        ):
            raise ValueError("Incorrect held-out count")
    return doc


def fit(c):
    import numpy as np

    cfg = config(c)
    data = capture.cases()
    n = np.array([len(seq) for seq, _ in data])
    y = np.array([targets for _, targets in data])
    path = capture.checked(c)
    x = np.zeros((capture.N, n.max(), f.source.W), dtype=np.float32)
    with path.open("rb") as raw:
        for i, size in enumerate(n):
            features = np.fromfile(raw, dtype="<f4", count=size * f.source.W).reshape(
                size, -1
            )
            x[i, :size] = f.source.f.gate.normalize(features)
    if not np.isfinite(x).all():
        raise ValueError("Invalid activation")
    keys = learn(x, y, n)
    ROOT.mkdir(exist_ok=True, parents=True)
    files = {}
    for arm, raw in install(head(c, BASE).read_bytes(), keys).items():
        head(c, arm).write_bytes(raw)
        files[arm] = checksum(head(c, arm))
    start = capture.TRAIN
    held = {
        a: metrics(x[start:], y[start:], n[start:], head(c, a).read_bytes())
        for a in ORDER[:-1]
    }
    f.STORE.save(
        marker(c), cfg, {"files": files, "held": held}, lambda file: checked(c, file)
    )
    print("Verified evidence projections on 24 held histories", c, held, flush=True)


probe = isolated(d)
probe.SCRIPT, probe.ROOT, probe.ORDER, probe.marker, probe.head, probe.checked = (
    SCRIPT,
    ROOT,
    ORDER,
    marker,
    head,
    checked,
)


def probe_check(c, file=None):
    doc = f.STORE.load(file or probe.assisted(c), probe.probe_config(c))
    data = {}
    for a in ORDER:
        path = probe.batch(c, a)
        if doc[a] != diag.hashes(path):
            raise ValueError("Changed locations or replies")
        item = diag.parse(path, diag.BOTH, d.layout.trial.engine.stage(c))
        if a == BASE:
            original = d.batch(c, d.FIT)
            if (
                diag.hashes(original) != read(d.assisted(c))["data"][d.FIT]
                or item[:3]
                != diag.parse(original, diag.BOTH, d.layout.trial.engine.stage(c))[:3]
            ):
                raise ValueError("Prior corrected direction did not reproduce")
        else:
            if item[0] != data[BASE][0]:
                raise ValueError("Changed evidence")
            for i, row in enumerate(item[2]):
                base = data[BASE][2][i][0]
                got = row[0]
                if (got[0], got[6], got[8], got[12:]) != (
                    base[0],
                    base[6],
                    base[8],
                    base[12:],
                ):
                    raise ValueError("Unrelated initial activation drift")
                if a == CARD and (got[9:11] != base[9:11] or got[4] != base[4]):
                    raise ValueError("Card update changed the opening verdict")
                if a == VALUES and got[7] != base[7]:
                    raise ValueError("Measurement edit changed card addressing")
                if a == BOTH and (
                    got[7] != data[CARD][2][i][0][7]
                    or got[9:11] != data[VALUES][2][i][0][9:11]
                ):
                    raise ValueError("The two pointer edits did not compose")
                if a == SWAP and (
                    got[7:9] != data[BOTH][2][i][0][7:9]
                    or got[9:11] != data[BOTH][2][i][0][9:11][::-1]
                ):
                    raise ValueError("Numeric positions did not exchange")
            if a == RESET and item[:3] != data[BASE][:3]:
                raise ValueError("Pointer rollback drift")
        data[a] = item
    return data


probe.probe_check = probe_check
model = SimpleNamespace(
    cap=f.cap,
    head=head,
    marker=marker,
    ORDER=ORDER,
    BASE=BASE,
    RESET=RESET,
    BOTH=BOTH,
    EDITS=EDITS,
    checked=checked,
    old=SimpleNamespace(ROUTE=d.FIT),
)
sessions = isolated(d.layout.trial)
sessions.SCRIPT, sessions.fit, sessions.parent = SCRIPT, model, d.sessions.engine
(
    sessions.engine.SCRIPT,
    sessions.engine.ROOT,
    sessions.engine.fit,
    sessions.engine.ORDER,
) = SCRIPT, ROOT / "sessions", model, ORDER
sessions.test.SCRIPT, sessions.test.ROOT, sessions.test.fit = (
    SCRIPT,
    ROOT / "controls",
    model,
)
sessions.COMPARE = (BASE, BOTH, RESET)


def verify_logic(c, p):
    checked(c)
    z = sessions.test.stage(c, p)
    before = z.checked(p, BASE)[:2]
    if (
        before != d.sessions.test.stage(c, p).checked(p, d.FIT)[:2]
        or before != z.checked(p, RESET)[:2]
        or before[1] != z.checked(p, BOTH)[1]
    ):
        raise ValueError("Reasoning control changed")


sessions.verify_logic = verify_logic


def jobs(c):
    from campaign import Work

    driver = f.cap.twin.job(f.cap.twin.CUTS[0]).command[:-2]
    yield Work(
        "locator-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--locator", c, "fit"),
        (capture.marker(c),),
    )
    yield Work(
        "locator-replay-" + c,
        probe.assisted(c),
        (*driver, SCRIPT.name, c, "probe"),
        (marker(c), d.assisted(c)),
    )
    deps = [marker(c), probe.assisted(c), d.sessions.engine.marker(c)]
    for a in ORDER:
        path = sessions.engine.stage(c).marker(a)
        yield Work(
            "locator-session-" + c + "-" + a,
            path,
            (*driver, SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(path)
    for p in (d.layout.trial.REPLAY, *d.layout.trial.logic.prior.PANELS):
        path = sessions.test.marker(c, p)
        yield Work(
            "locator-guard-" + c + "-" + p,
            path,
            (*driver, SCRIPT.name, c, p),
            (*deps, d.sessions.test.marker(c, p)),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, key = sys.argv[1:]
        if key == "fit":
            fit(c)
        elif key == "probe":
            probe.probe(c)
        elif key in d.layout.trial.logic.PANELS:
            sessions.independent(c, key)
        else:
            sessions.run(c, key)
