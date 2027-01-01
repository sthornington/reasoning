"""Learn five projections from the 120B teacher's two answers on the same evidence."""

import math
import struct
import sys
from pathlib import Path

import dense_three_quartet_fit as previous
import dense_three_select_runner as runner
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
prior = previous.fit
ROOT = prior.ROOT / "selection"
basis, CUTS, START, W = prior.basis, prior.CUTS, prior.START, prior.W
BASE, FULL, RESET, UNITS = prior.BASE, prior.FULL, prior.RESET, prior.UNITS
TASKS = prior.TASKS
maths = previous.model
RIDGE = maths.probe.RIDGE
ONLY, PLUS, NONE, WRONG = EDITS = ("only", "plus", "neutral", "opposite")
METHODS = (FULL, *EDITS)
ORDER = (BASE, *METHODS, RESET)


def marker(c):
    if c not in CUTS:
        raise ValueError("Unknown student")
    return ROOT / (c + ".json")


def head(c, a):
    if a in (BASE, FULL, RESET):
        return prior.head(c, a)
    if a not in EDITS:
        raise ValueError("Unknown selector")
    return marker(c).with_name(c + "-" + a + ".head")


def config(c):
    return {
        "program": checksum(SCRIPT),
        "runner": checksum(runner.SCRIPT),
        "previous": read(prior.marker(c))["digest"],
        "source": checksum(head(c, FULL)),
        "ridge": RIDGE,
    }


def targets(keys, votes):
    """The average and difference of the teacher votes factor out record choice."""
    import numpy as np

    if votes.shape != (len(keys),) or not np.all(np.abs(votes) <= 1):
        raise ValueError("Invalid teacher votes")
    who, polarity, swap, _ = maths.parent.tangent.layout(keys)
    addressed = np.array([k[0] in ("parcel", "inventory") for k in keys])
    rule = np.array([2 * k[5] - 1 for k in keys])
    avg = np.where(addressed, (votes + votes[swap]) / 2, votes)
    diff = np.where(addressed, who * (votes - votes[swap]) / 2, 0.0)
    return np.column_stack([rule, rule * polarity, avg, who * addressed, diff])


def product(h):
    return h[..., 0] * h[..., 1] * (h[..., 2] + h[..., 3] * h[..., 4])


def learn(x, h, w, guard, keys, votes):
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    z, four = maths.parent.initial(x, h, w, guard, keys, votes)
    labels = np.tile(targets(keys, votes), (4, 1))
    gram = z.T @ z
    gram.flat[:: len(gram) + 1] += RIDGE * gram.trace() / len(z)
    weights = cho_solve(cho_factor(gram, lower=True), z.T @ labels).astype("<f4")
    drift = float(np.max(np.abs(guard @ weights)))
    if not drift < 1e-4 or not np.isfinite(weights).all():
        raise ValueError("Invalid command projection")
    return (four, weights), drift


def predict(x, h, matrices):
    import numpy as np

    four, weights = matrices
    raw = (h + x @ four).reshape(-1, 8)
    base = maths.solver.signal_and_jacobian(raw)[0].reshape(x.shape[:2])
    vals = x @ weights
    together = product(vals)
    neutral = product(vals * [1, 1, 1, 0, 1])
    opposite = product(vals * [1, 1, 1, -1, 1])
    if not np.allclose(together + opposite, 2 * neutral):
        raise ValueError("Reversal did not isolate the selection term")
    return {
        FULL: base,
        ONLY: together,
        PLUS: base + together,
        NONE: base + neutral,
        WRONG: base + opposite,
    }


def crossfit(x, h, w, guard, keys, votes):
    import numpy as np

    fold = np.array([k[1] % 4 for k in keys])
    if set(fold) != set(range(4)):
        raise ValueError("Need four scenario folds")
    predictions = {a: np.full(x.shape[:2], np.nan) for a in METHODS}
    for i in range(4):
        mask = fold != i
        selected = [k for k, keep in zip(keys, mask, strict=True) if keep]
        mat, _ = learn(x[:, mask], h[:, mask], w, guard, selected, votes[mask])
        for a, v in predict(x[:, ~mask], h[:, ~mask], mat).items():
            predictions[a][:, ~mask] = v
        print("Held out fold", i, flush=True)
    if any(not np.isfinite(v).all() for v in predictions.values()):
        raise ValueError("Missing held predictions")
    return predictions


def metrics(predictions, questions, keys, original):
    src = basis.old.src
    ref = {
        k
        for k, q, v in zip(keys, questions, original, strict=True)
        if src.response(q, q.answer) == v
    }
    metrics = {}
    for a in METHODS:
        views = []
        for v in predictions[a]:
            codes = src.gate.signs(questions, v)
            rows = [
                [q.uid, s, 1, True, None] for q, s in zip(questions, codes, strict=True)
            ]
            views.append(src.scores.measure(questions, rows)[0])
        hits = [set.intersection(*(v[u] for v in views)) for u in UNITS]
        kept = hits[0] & ref
        if a == FULL:
            control = kept
        metrics[a] = {}
        for t in TASKS:
            idx = [i for i, k in enumerate(keys) if t == "total" or k[0] == t]
            q = maths.measure(predictions[a][:, idx], [keys[i] for i in idx])
            sets = [*hits, ref, kept, kept - control, control - kept]
            metrics[a][t] = [
                sum(t == "total" or k[0] == t for k in group) for group in sets
            ] + q
    return metrics


def packed(before, rows, width=W):
    if len(rows) != 5 * 4 * width or len(before) < 8 + 32 * width:
        raise ValueError("Invalid selector shape")
    prefix = before[: -8 - 32 * width]
    if before[len(prefix) :][:8] != struct.pack("<ii", 4, 4):
        raise ValueError("Unexpected comparison")
    attached = prefix + struct.pack("<ii", 4, 9) + before[-32 * width :]
    first, last = rows[: 12 * width], rows[16 * width :]
    negative = bytearray(rows[12 * width : 16 * width])
    for i in range(3, len(negative), 4):
        negative[i] ^= 128
    return {
        ONLY: prefix + struct.pack("<ii", 5, 0) + rows,
        PLUS: attached + rows,
        NONE: attached + first + bytes(4 * width) + last,
        WRONG: attached + first + negative + last,
    }


def checked(c, file=None):
    doc = prior.store.load(file or marker(c), config(c))
    ref = previous.checked(c)
    if set(doc["scores"]) != set(METHODS) or not 0 <= doc["drift"] < 1e-4:
        raise ValueError("Incomplete selector fit")
    saved = head(c, ONLY).read_bytes()[-20 * W :]
    if not all(math.isfinite(f[0]) for f in struct.iter_unpack("<f", saved)):
        raise ValueError("Nonfinite projection")
    payloads = packed(head(c, FULL).read_bytes(), saved)
    if (
        len(set(doc["files"].values())) != len(EDITS)
        or set(doc["files"]) != set(EDITS)
        or any(
            checksum(head(c, a)) != doc["files"][a] or head(c, a).read_bytes() != raw
            for a, raw in payloads.items()
        )
    ):
        raise ValueError("Counterfactual control changed")
    for a, parts in doc["scores"].items():
        if set(parts) != set(TASKS) or parts["total"] != [
            sum(r) for r in zip(*(parts[t] for t in TASKS[1:]), strict=True)
        ]:
            raise ValueError("Unmatched selector tasks")
        for t, r in parts.items():
            check = ref["scores"][FULL][t]
            n = 1536 if t == "total" else 384
            if (
                len(r) != 15
                or any(type(i) != int or not 0 <= i <= n for i in r)
                or max(r[1:3]) > n // 2
                or r[3] > n // 4
                or r[4] > n // 12
                or not r[6] <= min(r[5], r[0])
                or r[5] != check[9]
                or check[10] + r[7] - r[8] != r[6]
                or max(r[11:13]) > r[10]
                or r[11] + r[13] - r[14] != r[12]
                or r[9] < 2 * r[10]
                or (
                    a == FULL
                    and (r[:9] != check[4:13] or r[9:] != ref["quartets"][FULL][t])
                )
            ):
                raise ValueError("Inconsistent selector counts")
    return doc


def run(c):
    if marker(c).exists():
        return checked(c)
    import numpy as np

    previous.checked(c)
    cfg = config(c)
    (x, h, w, g, keys, votes, orig), qs = prior.load(c)
    args = x, h, w, g, keys, votes
    held = crossfit(*args)
    (four, weights), drift = learn(*args)
    if not np.array_equal(four, basis.matrix(c, FULL)):
        raise ValueError("Four does not reproduce")
    ROOT.mkdir(exist_ok=True, parents=True)
    doc = {"files": {}, "drift": drift, "scores": metrics(held, qs, keys, orig)}
    for a, raw in packed(head(c, FULL).read_bytes(), weights.T.tobytes()).items():
        head(c, a).write_bytes(raw)
        doc["files"][a] = checksum(head(c, a))
    if config(c) != cfg:
        raise ValueError("Modified source during fit")
    prior.store.save(marker(c), cfg, doc, lambda p: checked(c, p))
    for a, row in doc["scores"].items():
        print(c, a, *row["total"], flush=True)
    return doc


def jobs():
    from campaign import Work

    for c in CUTS:
        yield Work(
            "selection-fit-" + c,
            marker(c),
            ("flock", ".local/twin-fit.lock", "./run-block-cut", "--selection-fit", c),
            (prior.marker(c),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (cut,) = sys.argv[1:]
        run(cut)
