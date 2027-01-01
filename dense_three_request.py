"""Separate learning to choose a tool from writing its arguments after pruning."""

import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_request_capture as capture
import dense_three_request_probe as probe
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = capture.ROOT / "fit"
prev = probe.previous
f = prev.f
BASE, SOURCE, ARGS, JOINT, PAIRS, SWAP, RESET = ORDER = (
    "direction",
    "source",
    "fields",
    "joint",
    "paired",
    "exchange",
    "rollback",
)
EDITS = ORDER[1:-1]
NEW = slice(f.OFFSET, f.OFFSET + 23 * f.WIDTH)
CHANGES = ((0, 3), (1, 4), (2, 5), (4, 5), (6, 7))
SAME = ((0, 1), (0, 2), (3, 4))
ALPHA = 0.001


def marker(c):
    if c not in f.cap.CUTS:
        raise ValueError("Unknown physical size")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown request treatment")
    if a in (BASE, RESET):
        return prev.head(c, prev.FIT)
    return ROOT / (c + "-" + a + ".head")


def config(c):
    prev.checked(c)
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(head(c, BASE)),
        "capture": read(capture.marker(c))["digest"],
        "old": read(f.capture.marker(c))["digest"],
        "method": checksum(f.SCRIPT),
        "alpha": ALPHA,
        "change": [list(p) for p in CHANGES],
        "same": [list(p) for p in SAME],
    }


def pairs(n, indices):
    if n % 10 or any(not (0 <= a < 10 and 0 <= b < 10) for a, b in indices):
        raise ValueError("Incomplete evidence group")
    return [(i + a, i + b) for i in range(0, n, 10) for a, b in indices]


def learn(x, roles):
    import numpy as np

    # All new openings first. The 96 training groups have ten histories each.
    n = capture.data.N
    if (
        len(x) != len(roles)
        or len(x) != capture.TRAIN + 1512
        or n != 960
        or not np.all((roles >= -1) & (roles < 23))
    ):
        raise ValueError("Unregistered training records")
    targets = np.eye(24)[roles, :23]
    direct = f.source.projection(x, targets, ALPHA).T.astype("<f4")
    contrast = pairs(n, CHANGES) + pairs(n, SAME)
    left, right = np.array(contrast).T
    if [roles[a] == roles[b] for a, b in contrast] != [False] * 480 + [True] * 288:
        raise ValueError("Incorrect counterfactual labels")
    delta = x[right] - x[left]
    outcomes = targets[right, :3] - targets[left, :3]
    # Normalize each activation contrast independently of its original magnitude.
    norm = np.linalg.norm(delta, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Unmeasurable contrast")
    weight = 1 / norm
    stacked = np.vstack((x, weight[:, None] * delta))
    signed = np.vstack((targets[:, :3], weight[:, None] * outcomes))
    first = f.source.projection(stacked, signed, ALPHA).T.astype("<f4")
    if not np.isfinite(first).all() or not np.isfinite(direct).all():
        raise ValueError("Invalid parameters")
    return direct.tobytes(), first.tobytes()


def install(before, weights, paired):
    if (
        len(before) != f.LENGTH + 8 + 9 * 4 * f.source.W
        or len(weights) != 23 * f.WIDTH
        or len(paired) != 3 * f.WIDTH
    ):
        raise ValueError("Incorrect command payload")
    n = 3 * f.WIDTH
    initial = before[NEW]
    swapped = (
        weights[f.WIDTH : 2 * f.WIDTH] + weights[: f.WIDTH] + weights[2 * f.WIDTH :]
    )
    return {
        a: before[: NEW.start] + body + before[NEW.stop :]
        for a, body in (
            (SOURCE, weights[:n] + initial[n:]),
            (ARGS, initial[:n] + weights[n:]),
            (JOINT, weights),
            (PAIRS, paired + weights[n:]),
            (SWAP, swapped),
        )
    }


def assess(x, roles, raw):
    import numpy as np

    # 384 earlier openings and 372 continuation positions followed by 120 + 120 new openings.
    if len(x) != 996 or len(x) != len(roles):
        raise ValueError("Wrong held set")
    w = np.frombuffer(
        raw, dtype="<f4", offset=NEW.start, count=25 * f.source.D
    ).reshape(25, -1)
    scores = x @ w.T
    slots = scores[:, :23]
    selected = (slots.max(axis=1) >= probe.diag.probe.MINIMUM) & (
        scores[:, 24] >= probe.diag.probe.DETECT
    )
    correct = (slots.argmax(axis=1) == roles) & selected
    result = [int(correct[:384].sum()), int(correct[384:756].sum())]
    for start in (756, 876):
        hits = correct[start : start + 120]
        result.extend(
            [
                int(hits.sum()),
                *(
                    sum(int(hits[i] and hits[j]) for i, j in pairs(120, t))
                    for t in (CHANGES, SAME)
                ),
            ]
        )
    return result


def checked(c, file=None):
    doc = f.STORE.load(file or marker(c), config(c))
    before = head(c, BASE).read_bytes()
    proposed = install(
        before,
        head(c, JOINT).read_bytes()[NEW],
        head(c, PAIRS).read_bytes()[f.OFFSET : f.OFFSET + 3 * f.WIDTH],
    )
    if (
        set(doc["files"]) != set(EDITS)
        or len(set(doc["files"].values()) | {checksum(head(c, BASE))}) != 6
        or set(doc["held"]) != set(ORDER[:-1])
    ):
        raise ValueError("Incomplete intervention set")
    for a, raw in proposed.items():
        if checksum(head(c, a)) != doc["files"][a] or head(c, a).read_bytes() != raw:
            raise ValueError("Changes outside intended rows")
    for counts in doc["held"].values():
        if any(
            not 0 <= v <= n
            for v, n in zip(counts, (384, 372, 120, 60, 36, 120, 60, 36), strict=True)
        ):
            raise ValueError("Invalid held score")
    return doc


def fit(c):
    import numpy as np

    cfg = config(c)

    def load(module):
        path = module.checked(c)
        x = np.fromfile(path, dtype="<f4", count=module.N * f.source.D).reshape(
            module.N, -1
        )
        return f.source.f.gate.normalize(x.astype(float))

    old = load(f.capture)
    new = load(capture)
    original, train = f.labels()
    original = np.where(np.isin(original, (14, 18)), 6, original)
    labels = np.array(capture.examples()[1])
    n = capture.TRAIN
    x = np.vstack((new[:n], old[train]))
    y = np.concatenate((labels[:n], original[train]))
    if len(x) != 3576 or np.any(y >= 23):
        raise ValueError("Wrong fit partition")
    weights, paired = learn(x, y)
    before = head(c, BASE).read_bytes()
    ROOT.mkdir(exist_ok=True, parents=True)
    files = {}
    for a, raw in install(before, weights, paired).items():
        head(c, a).write_bytes(raw)
        files[a] = checksum(head(c, a))
    held = np.vstack((old[~train], new[n:]))
    truth = np.concatenate((original[~train], labels[n:]))
    results = {a: assess(held, truth, head(c, a).read_bytes()) for a in ORDER[:-1]}
    f.STORE.save(
        marker(c), cfg, {"files": files, "held": results}, lambda file: checked(c, file)
    )
    print("Verified opening and argument controls", c, results, flush=True)


model = SimpleNamespace(
    cap=f.cap,
    head=head,
    marker=marker,
    ORDER=ORDER,
    BASE=BASE,
    RESET=RESET,
    BOTH=JOINT,
    EDITS=EDITS,
    checked=checked,
    old=SimpleNamespace(ROUTE=prev.FIT),
)
sessions = isolated(prev.layout.trial)
sessions.SCRIPT, sessions.fit, sessions.parent = SCRIPT, model, prev.sessions.engine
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
sessions.COMPARE = (BASE, JOINT, PAIRS, RESET)


def verify_logic(c, p):
    checked(c)
    z = sessions.test.stage(c, p)
    before = z.checked(p, BASE)[:2]
    if (
        before != prev.sessions.test.stage(c, p).checked(p, prev.FIT)[:2]
        or before != z.checked(p, RESET)[:2]
        or any(before[1] != z.checked(p, a)[1] for a in (JOINT, PAIRS))
    ):
        raise ValueError("Reasoning control changed")


sessions.verify_logic = verify_logic


def jobs(c):
    from campaign import Work

    driver = f.cap.twin.job(f.cap.twin.CUTS[0]).command[:-2]
    yield Work(
        "requests-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--request-rows", c, "fit"),
        (capture.marker(c), prev.marker(c)),
    )
    deps = [marker(c), prev.sessions.engine.marker(c), probe.marker(c)]
    for a in ORDER:
        path = sessions.engine.stage(c).marker(a)
        yield Work(
            "requests-session-" + c + "-" + a,
            path,
            (*driver, SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(path)
    for p in (prev.layout.trial.REPLAY, *prev.layout.trial.logic.prior.PANELS):
        path = sessions.test.marker(c, p)
        yield Work(
            "requests-guard-" + c + "-" + p,
            path,
            (*driver, SCRIPT.name, c, p),
            (*deps, prev.sessions.test.marker(c, p)),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, key = sys.argv[1:]
        if key == "fit":
            fit(c)
        elif key in prev.layout.trial.logic.PANELS:
            sessions.independent(c, key)
        else:
            sessions.run(c, key)
