"""Cross-fit the nonlinear comparison in exported students using only prior training worlds."""

import math
import sys
from pathlib import Path

import dense_three_margin_math as model
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
basis = model.basis
ROOT = basis.ROOT.parent / "margins"
prior, data, cap, store = basis.prior, basis.data, basis.cap, basis.store
CUTS, W, START, UNITS = basis.CUTS, basis.W, basis.START, basis.UNITS
BASE, FULL, RESET = basis.BASE, basis.FULL, basis.RESET
EDITS = model.EDITS
METHODS = (FULL, *EDITS)
ORDER = (BASE, *METHODS, RESET)
TASKS = ("total", *data.panel.FAMILIES)


def marker(cut):
    if cut not in CUTS:
        raise ValueError("Unknown cut")
    return ROOT / (cut + ".json")


def head(cut, a):
    if a in (BASE, FULL, RESET):
        return basis.head(cut, a)
    if a not in EDITS:
        raise ValueError("Unknown edit")
    return marker(cut).with_name(cut + "-" + a + ".head")


def config(cut):
    return {
        "program": checksum(SCRIPT),
        "math": checksum(Path(model.__file__)),
        "reference": read(basis.marker(cut))["digest"],
        "initial": checksum(head(cut, FULL)),
        "training": [
            read(prior.marker(prior.CROSS, cut, a))["digest"]
            for a in (prior.BASE, prior.RESET)
        ],
        "teacher": read(cap.long.DEST)["digest"],
        "sources": [
            checksum(m.SCRIPT)
            for m in (prior, basis, data, basis.old, basis.old.src, cap, cap.long)
        ],
    }


def checked(cut, file=None):
    doc = store.load(file or marker(cut), config(cut))
    basis.checked(cut)
    before = head(cut, FULL).read_bytes()
    if (
        set(doc["files"]) != set(EDITS)
        or set(doc["scores"]) != set(METHODS)
        or len({x[0] for x in doc["files"].values()}) != len(EDITS)
    ):
        raise ValueError("Missing comparisons")
    for a, (sha, start, end, steps, drift, change) in doc["files"].items():
        p = head(cut, a)
        raw = p.read_bytes()
        if (
            sha != checksum(p)
            or raw == before
            or raw[: -32 * W] != before[: -32 * W]
            or len(raw) != len(before)
            or not 0 <= drift < 1e-4
            or not 0 < change < math.inf
            or not 0 < end < start < math.inf
            or not 1 <= steps <= model.STEPS
        ):
            raise ValueError("Invalid stored margin edit")
    for a, by_task in doc["scores"].items():
        if set(by_task) != set(TASKS):
            raise ValueError("Missing tasks")
        for task, counts in by_task.items():
            n = 1536 if task == "total" else 384
            if len(counts) != 14 or not all(
                type(i) == int and 0 <= i <= n for i in counts
            ):
                raise ValueError("Unexpected calibration count")
            (
                _training,
                first,
                second,
                pair,
                all_four,
                flips,
                stable,
                sets,
                codes,
                ref,
                kept,
                gain,
                lost,
                miss,
            ) = counts
            if (
                not all_four <= pair <= min(first, second)
                or max(flips, stable) > n // 2
                or sets > n // 4
                or codes > n // 12
                or kept + miss != ref
                or kept > all_four
                or doc["scores"][FULL][task][10] + gain - lost != kept
            ):
                raise ValueError("Unmatched paired outcomes")
        if by_task["total"] != [
            sum(row) for row in zip(*(by_task[t] for t in TASKS[1:]), strict=True)
        ]:
            raise ValueError("Nonadditive tasks")
    return doc


def load(cut):
    import numpy as np

    x0, h0, w, guard = basis.old.load(cut)
    more = [
        basis.states(basis.inputs.instrument().stage(p, cut).checked())
        for p in basis.inputs.PANELS
    ]
    x = np.stack([*x0, *(a for a, _ in more)])
    h = np.stack([*h0, *(b for _, b in more)])
    qs, keys, votes, _ = basis.old.src.observations(cut)
    p = prior.CROSS
    z = prior.engine(cut).experiment().stage(p)
    original = z.checked(p, prior.BASE)
    if original[:2] != z.checked(p, prior.RESET)[:2]:
        raise ValueError("Changed intact calibration")
    replies = basis.old.src.scores.prev.direct.score.bridge.decode(qs, original[0])
    ref = np.array(
        [
            basis.old.src.response(q, s) if done else 0
            for q, (_, s, _, done, _) in zip(qs, replies, strict=True)
        ]
    )
    return (x, h, w, guard, keys, votes[0], ref), qs


def crossfit(x, h, w, guard, keys, votes, original, arms=EDITS):
    import numpy as np

    fold = np.array([k[1] % 4 for k in keys])
    if set(fold) != {0, 1, 2, 3}:
        raise ValueError("Expected four whole-scenario folds")
    held = {a: np.full(h.shape, np.nan) for a in (FULL, *arms)}
    for i in range(4):
        train = fold != i
        part = [k for k, ok in zip(keys, train, strict=True) if ok]
        files, _ = model.learn(
            x[:, train],
            h[:, train],
            w,
            guard,
            part,
            votes[train],
            original[train],
            arms,
        )
        for a, m in files.items():
            held[a][:, ~train] = h[:, ~train] + x[:, ~train] @ m
        print("Completed held fold", i, flush=True)
    if not all(np.isfinite(v).all() for v in held.values()):
        raise ValueError("Missing held-out predictions")
    files, info = model.learn(x, h, w, guard, keys, votes, original, arms)
    return held, files, info


def score(qs, args, held, files):
    x, h, _, _, keys, _, original = args
    expected = [basis.old.src.response(q, q.answer) for q in qs]
    ref = {k for k, i, g in zip(keys, original, expected, strict=True) if i == g}

    def retain(states):
        return [basis.old.counts(qs, a) for a in states]

    def shared(views, u):
        return set.intersection(*(v[u] for v in views))

    base = shared(retain(held[FULL]), "answer") & ref
    result = {}
    for a, states in held.items():
        views = retain(states)
        train = retain(h + x @ files[a])
        all_views = [shared(views, u) for u in UNITS]
        kept = all_views[0] & ref
        entries = [
            shared(train, "answer"),
            views[0]["answer"],
            views[1]["answer"],
            shared(views[:2], "answer"),
            *all_views,
            ref,
            kept,
            kept - base,
            base - kept,
            ref - kept,
        ]
        result[a] = {
            task: [
                sum(task == "total" or k[0] == task for k in items) for items in entries
            ]
            for task in TASKS
        }
    return result


def run(cut):
    if marker(cut).exists():
        return checked(cut)
    import numpy as np

    basis.checked(cut)
    cfg = config(cut)
    args, qs = load(cut)
    held, files, info = crossfit(*args)
    if not np.array_equal(files[FULL], basis.matrix(cut, FULL)):
        raise ValueError("Could not reproduce four-view weights exactly")
    ROOT.mkdir(exist_ok=True, parents=True)
    prefix = head(cut, FULL).read_bytes()[: -32 * W]
    doc = {"files": {}, "scores": score(qs, args, held, files)}
    for a in EDITS:
        p = head(cut, a)
        p.write_bytes(prefix + files[a].T.tobytes())
        restored = np.frombuffer(p.read_bytes()[-32 * W :], "<f4").reshape(8, W).T
        if not np.array_equal(restored, files[a]):
            raise ValueError("Unstable serialization")
        doc["files"][a] = [
            checksum(p),
            *info[a],
            float(np.linalg.norm(restored - files[FULL])),
        ]
    if config(cut) != cfg:
        raise ValueError("Input changed during calibration")
    store.save(marker(cut), cfg, doc, lambda p: checked(cut, p))
    for a, v in doc["scores"].items():
        print(cut, a, v["total"], flush=True)


def jobs():
    from campaign import Work

    for cut in CUTS:
        yield Work(
            "margin-fit-" + cut,
            marker(cut),
            ("flock", ".local/twin-fit.lock", "./run-block-cut", "--margin-fit", cut),
            (basis.marker(cut), prior.marker(prior.CROSS, cut, prior.RESET)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (cut,) = sys.argv[1:]
        run(cut)
