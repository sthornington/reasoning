"""Transfer and refit frozen decision readers at the last narrowed layer."""

from collections import Counter
from itertools import product
from pathlib import Path

import dense_scale_bridge as b
import dense_scale_cut_trace as t
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

x, s, p, j, c = b.x, t.s, t.p, t.j, t.c
SCRIPT = Path(__file__)
READY = t.ROOT / "readers.json"
START = "**Is the decision readable in the compressed model's own coordinates?**"
FILES = {"uncut": (x.PARENT, c.BASE), "fit": (x.FIT, x.FIT)}
ACTIONS = ("FACT", "WEB", "YES", "NO")
METHODS = ("direct", "product")
HISTORY = ("absent", "substitute")
WD = t.f.W
SITE = 2 * x.K + 1


def sources():
    return (
        *(x.marker(m) for m in x.ORDER),
        t.stage().marker(c.BASE),
        t.stage().marker(x.FIT),
        t.stage().marker(c.RESET),
        p.f.teacher.marker(s.TRAIN),
        t.f.steps.d.READY,
        t.READY,
    )


def config():
    return {
        "driver": checksum(SCRIPT),
        "dependencies": [checksum(Path(o.__file__)) for o in (p, p.f, b, x, t)],
        "captures": [read(v)["digest"] for v in sources()],
        "penalty": p.RIDGE,
        "after": x.K,
    }


def normalize(z):
    import numpy as np

    z = z.astype(float)
    n = np.linalg.norm(z, axis=1, keepdims=True)
    if (n <= 0).any() or not np.isfinite(n).all():
        raise ValueError("Invalid residual state")
    return z / n


def readout(states, targets):
    import numpy as np

    a = normalize(states)
    if len(targets) != len(a) or not np.isfinite(targets).all():
        raise ValueError("Invalid supervision")
    return a.T @ p.fit(a @ a.T, np.arange(len(a)), targets)


def reversal(qs, scores):
    import numpy as np

    if scores.shape != (len(qs), 5) or not np.isfinite(scores).all():
        raise ValueError("Missing comparison scores")
    signs = np.array(
        [p.f.response(q, q.answer) * (-1 if q.code == "ba" else 1) for q in qs]
    )
    pairs = t.f.pairs.partners(qs)
    first = [i for i, q in enumerate(qs) if not q.side]
    out = []
    for name in METHODS:
        margin = signs * p.scores(scores)[name]
        hits = Counter(
            (qs[i].group, qs[i].code)
            for i in first
            if margin[i] > 0 and margin[pairs[i]] > 0
        )
        out.append(
            [
                int(sum(margin > 0)),
                sum(hits.values()),
                int(sum(margin[i] < 0 and margin[pairs[i]] < 0 for i in first)),
                sum(v == 2 for v in hits.values()),
            ]
        )
    return out


def decisions(pred, targets):
    import numpy as np

    if (
        len(targets) % 4
        or pred.shape != (len(targets), 4)
        or not np.isfinite(pred).all()
        or not np.isfinite(targets).all()
        or (targets.reshape(-1, 4)[:, :3] != [0, 0, 1]).any()
        or not np.isin(targets[3::4], [2, 3]).all()
    ):
        raise ValueError("Different four-way design")
    win = (pred.argmax(axis=1) == targets) & (
        (pred == pred.max(axis=1, keepdims=True)).sum(axis=1) == 1
    )
    a, u, v, w = win.reshape(-1, 4).T
    return list(
        map(
            int,
            (
                sum(win),
                sum(a & u & v & w),
                sum(a & v) + sum(u & w),
                sum(v & w),
                sum(a & u),
            ),
        )
    )


def targets():
    import numpy as np

    gold = np.array([ACTIONS.index(v["gold"]) for v in t.f.steps.d.panel()])
    if len(gold) != 2 * t.f.HISTORY or x.HISTORY != tuple(
        i for i in range(t.f.HISTORY) if i % 8 < 4
    ):
        raise ValueError("Wrong training rows")
    z = np.array(x.HISTORY)
    return np.eye(len(ACTIONS))[gold[z]], gold[t.f.HISTORY + z], z


def evaluate(qa, tool, states, panels, held, indices):
    data = normalize(states)
    result = {}
    for k, qs in enumerate(panels):
        start = t.N * k
        result[t.PANELS[k]] = reversal(qs, data[start : start + len(qs)] @ qa)
    preds = data[2 * t.N + indices] @ tool
    for k, mode in enumerate(HISTORY):
        index = (indices % 32 >= 16) == k
        result[mode] = decisions(preds[index], held[index])
    return result


def check_results(results):
    if set(results) != set(FILES):
        raise ValueError("Missing reader")

    def valid(vals, caps):
        return len(vals) == len(caps) and all(
            type(v) is int and 0 <= v <= cap for v, cap in zip(vals, caps, strict=True)
        )

    for items in results.values():
        if set(items) != set(FILES):
            raise ValueError("Missing receiver")
        for doc in items.values():
            if set(doc) != set(t.PANELS[:2] + HISTORY):
                raise ValueError("Missing panel")
            for name in t.PANELS[:2]:
                if len(doc[name]) != len(METHODS):
                    raise ValueError("Missing readout")
                for vals in doc[name]:
                    if not valid(vals, [384, 192, 192, 96]):
                        raise ValueError("Invalid score")
                    n, r, w, double = vals
                    if 2 * r > n or 2 * w > 384 - n or 2 * double > r:
                        raise ValueError("Unmatched reversal counts")
            for name in HISTORY:
                vals = doc[name]
                if not valid(vals, [96, 24, 48, 24, 24]):
                    raise ValueError("Wrong action counts")
                n, complete, card, month, keep = vals
                if (
                    2 * complete > card
                    or complete > min(month, keep)
                    or 2 * max(card, month + keep) > n
                ):
                    raise ValueError("Unmatched evidence counts")
    return results


def checked(file=READY):
    return check_results(j.c.load(file, config()))


def run():
    if READY.is_file():
        return checked()
    cfg = config()
    for m in x.ORDER:
        x.checked(m, verify=True)
    z = t.stage()
    for m in (c.BASE, x.FIT, c.RESET):
        z.checked(m, verify=True)
    t.checked()
    fit_qs = s.study()[s.TRAIN]
    teacher = p.f.teacher.checked(s.TRAIN)["rows"]
    y = p.labels(fit_qs, teacher)
    y2, held, indices = targets()
    train = x.examples()[: x.N]
    test = t.inputs()["held"]
    if set(map(tuple, train)) & set(map(tuple, test)) or len(train) != len(y) + len(y2):
        raise ValueError("Overlapping or incomplete split")
    readers = {}
    for name, (a, _) in FILES.items():
        _, v = b.samples(a)
        readers[name] = (readout(v[: len(y)], y), readout(v[len(y) :], y2))
    results = {m: {} for m in FILES}
    panels = [s.study()[s.TEST], t.rep.x.panel().study()[s.TEST]]
    for name, (_, v) in FILES.items():
        held_states = t.trace(z, v)[:, SITE * WD : (SITE + 1) * WD].copy()
        for m, (qa, tool) in readers.items():
            results[m][name] = evaluate(qa, tool, held_states, panels, held, indices)
    check_results(results)
    j.c.save(READY, cfg, results, checked)
    print("Held readers verified", results, flush=True)


def job():
    from campaign import Work

    return Work(
        "scale-reader-transfer",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--scale-reader"),
        sources(),
    )


def report():
    if not READY.is_file():
        return []
    doc = checked()
    rows = []
    evidence = []
    for a, v in product(FILES, repeat=2):
        for name in t.PANELS[:2]:
            for method, vals in zip(METHODS, doc[a][v][name], strict=True):
                rows.append(row(a, v, name, method, *vals))
        for name in HISTORY:
            evidence.append(row(a, v, name, *doc[a][v][name]))
    return [
        START
        + " [Frozen readers](ACTIVATIONS.md#is-a-decision-still-readable-after-the-228b-cut). Train and Test identify the files supplying activations after layer 22. The 120B model supplied the training replies. Direct predicts the reply. Product multiplies readings of the premise and instruction. Correct counts individual replies out of 384. Right and Wrong count premise reversals out of 192. Both requires a correct reversal under both instructions with one answer format, out of 96.",
        "",
        *table("Train/Test/Panel/Reader/Correct/Right/Wrong/Both", rows, 4),
        "Each synthetic evidence row covers 96 decisions in 24 sets of four. Complete requires all four actions. Name requires both actions as we change the name, out of 48. Month requires both actions when we change the month and have the matching name. Keep requires looking for the missing name twice when the month changes. Both month tests are out of 24. These diagnostic readers see individual prompts and always choose among four actions. They cannot generate a search.",
        "",
        *table("Train/Test/Evidence/Correct/Complete/Name/Month/Keep", evidence, 3),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
