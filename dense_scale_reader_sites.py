"""Select where to read a decision using grouped training folds at each width."""

from pathlib import Path

import dense_scale_reader_trace as v
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

l, t, c, x, j = v.a, v.t, v.c, v.x, v.j
SCRIPT = Path(__file__)
READY = v.ROOT / "sites.json"
START = "**Can training groups identify useful sites in both networks?**"
LAYERS = tuple(range(26))


def deps():
    return (
        v.stage().marker(c.RESET),
        l.READY,
        t.r.marker(c.BASE),
        t.f.steps.capture().marker(c.BASE),
    )


def config():
    return {"script": checksum(SCRIPT), "captures": [read(f)["digest"] for f in deps()]}


def choose(summaries):
    def key(k):
        n, r, w, b = summaries[k][0]
        return b, r, -w, n, -k

    def action(k):
        n, b, ca, mo, _ = summaries[k][1]
        return b, mo, ca, n, -k

    return [max(range(len(summaries)), key=score) for score in (key, action)]


def held_names(x0, gold, indices):
    import numpy as np

    if len(indices) != 192 or len(gold) != len(x0) or len(x0) != len(indices):
        raise ValueError("Missing exhibits")
    gram = x0 @ x0.T
    out = np.empty_like(gold)
    groups = indices // 32
    if set(groups) != set(range(12)) or any(sum(groups == k) != 16 for k in range(12)):
        raise ValueError("Changed exhibit partition")
    for k in range(12):
        keep = groups != k
        out[~keep] = gram[np.ix_(~keep, keep)] @ l.p.fit(gram, keep, gold)
    return out


def actions(scores, targets, indices):
    import numpy as np

    expected = np.array(x.HISTORY)
    if not np.array_equal(indices, expected):
        raise ValueError("Changed history order")
    sub = indices % 32 >= 16
    z = scores[sub]
    y = targets[sub]
    out = l.decisions(z, y)
    correct = (z.argmax(axis=1) == y) & (
        (z == z.max(axis=1, keepdims=True)).sum(axis=1) == 1
    )
    return out, int(correct.reshape(12, 8).all(axis=1).sum())


def check(doc):
    if set(doc) != set(l.FILES):
        raise ValueError("Missing width")

    def valid(seq, cap):
        if len(seq) != len(cap) or any(
            type(n) is not int or n < 0 or n > lim
            for n, lim in zip(seq, cap, strict=True)
        ):
            raise ValueError("Score out of range")

    for m in doc.values():
        if (
            len(m["train"]) != 26
            or len(m["test"]) != 26
            or m["pick"] != choose(m["train"])
        ):
            raise ValueError("Wrong layer choice")
        for train, test in zip(m["train"], m["test"], strict=True):
            a, b = train
            initial, repeat, history, double = test
            valid(a, [288, 144, 144, 72])
            for score in (initial, repeat):
                valid(score, [384, 192, 192, 96])
            for score in (b, history):
                valid(score, [96, 24, 48, 24, 24])
            valid([double], [12])
            if double * 2 > history[1]:
                raise ValueError("Wrong number of complete cases")
    return doc


def checked(file=READY):
    return check(j.c.load(file, config()))


def inputs(m):
    import numpy as np

    width = l.WD
    if m == "fit":
        z = t.trace(v.stage(), c.BASE)
        return z[:, : 52 * width].copy()
    if m != "uncut":
        raise ValueError("Unknown network")
    q = t.trace(t.r, c.BASE)[: t.r.N, : 52 * width]
    h = t.trace(t.f.steps.capture(), c.BASE)[list(x.HISTORY), : 52 * width]
    return np.vstack([q, h])


def run():
    import numpy as np

    if READY.is_file():
        return checked()
    cfg = config()
    l.checked()
    v.validate(c.RESET)
    v.validate(c.BASE)
    for z in (t.r, t.f.steps.capture()):
        z.checked(c.BASE, verify=True)
    qs = l.s.study()[l.s.TRAIN]
    y = l.p.labels(qs, l.p.f.teacher.checked(l.s.TRAIN)["rows"])
    folds = np.array([l.p.fold(q) for q in qs])
    labels, gold, ix = l.targets()
    candidates = {}
    results = {}
    for m in l.FILES:
        states = inputs(m)
        train = []
        readers = []
        for k in LAYERS:
            z = l.normalize(states[:, 2 * k * l.WD : (2 * k + 1) * l.WD])
            a, b = z[: len(qs)], z[len(qs) :]
            comp = l.reversal(qs, l.p.cross(a, y, folds))[1]
            action = actions(held_names(b, labels, ix), labels.argmax(axis=1), ix)[0]
            train.append([comp, action])
            readers.append((l.readout(a, y), l.readout(b, labels)))
        results[m] = {"train": train, "pick": choose(train)}
        candidates[m] = readers
    panels = [l.s.study()[l.s.TEST], t.rep.x.panel().study()[l.s.TEST]]
    for m, (_, file) in l.FILES.items():
        t.stage().checked(file, verify=True)
        z = t.trace(t.stage(), file)
        test = []
        for k, (qa, tool) in enumerate(candidates[m]):
            features = l.normalize(z[:, 2 * k * l.WD : (2 * k + 1) * l.WD])
            replies = [
                l.reversal(q, features[t.N * i : t.N * (i + 1)] @ qa)[1]
                for i, q in enumerate(panels)
            ]
            sub, double = actions(features[2 * t.N + ix] @ tool, gold, ix)
            test.append([*replies, sub, double])
        results[m]["test"] = test
        for k in [*results[m]["pick"], 23, 25]:
            print("Verified site", m, k, results[m]["train"][k], test[k], flush=True)
    j.c.save(READY, cfg, check(results), checked)


def job():
    from campaign import Work

    return Work(
        "recipient-reader-sites",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--reader-sites"),
        deps(),
    )


def report():
    if not READY.is_file():
        return []
    data = checked()
    training = []
    tests = []
    for m, doc in data.items():
        for k, (train, test) in enumerate(zip(doc["train"], doc["test"], strict=True)):
            label = (
                " + ".join(
                    p
                    for p, n in zip(("question", "action"), doc["pick"], strict=True)
                    if n == k
                )
                or "—"
            )
            training.append(row(m, k, label, *train[0], *train[1]))
            tests.append(row(m, k, *test[0], *test[1], *test[2], test[3]))
    return [
        START
        + " [Selection protocol](ACTIVATIONS.md#where-can-the-recipient-use-its-own-signals). Each layer uses its own fitted readers before the feed-forward branch. Folds hold out complete problems or exhibits. The comparison columns show individual answers, right and wrong premise reversals and reversals correct for both instructions. Evidence uses only equal-length substitutions. Selection uses the first table alone.",
        "",
        *table(
            "File/Layer/Pick/Answers/Right/Wrong/Both/Actions/Sets/Name/Month/Keep",
            training,
            3,
        ),
        "Held results on the original and shifted comparison panels, then on the twelve reserved exhibit names. Sets counts groups of four correct actions out of 24. Twice requires both opposing instructions on the same exhibit out of twelve. These readers choose from fixed options.",
        "",
        *table(
            "File/Layer/Initial/Right/Wrong/Both/Shifted/Right/Wrong/Both/Actions/Sets/Name/Month/Keep/Twice",
            tests,
            2,
        ),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
