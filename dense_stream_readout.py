"""Cross the native student state with only the missing parent's vocabulary term."""

import sys
from pathlib import Path

import dense_stream_table as table
from binding_portable import checksum
from followups import row
from width_study import read

p, c, path = table.p, table.c, table.path
fold = path.fold
ARMS = (path.trials.BEFORE, *fold.EDITS[1:])
BASE, FULL, SHIFT = ("retained", "restored", "shifted")
MODES = (BASE, FULL, SHIFT)
START = "**Can the missing output columns alone restore decisions?**"
CARD = "**Did a supplied card work like a returned card?**"


def marker(k, arm):
    if k not in fold.LAYOUTS or arm not in ARMS:
        raise ValueError("Unexpected trajectory")
    return table.ROOT / (k + "-" + arm + ".json")


def config(k, arm):
    marker(k, arm)
    return {
        "driver": checksum(Path(__file__)),
        "readout": table.config(),
        "intact": read(table.DONE)["digest"],
        "path": read(path.marker(k, arm))["digest"],
        "arm": arm,
        "group": p.EXPECTED[k],
    }


def supplied(current, gold):
    n = len(gold)
    if n not in (64, 128) or len(current) != n:
        raise ValueError("Missing histories")
    fact, web = table.ACTIONS["FACT"], table.ACTIONS["WEB"]
    if any(
        not (
            gold[i] == gold[i + 3]
            and gold[i] in (table.ACTIONS["YES"], table.ACTIONS["NO"])
            and gold[i + 4] == gold[i + 6] == web
            and gold[i + 2] == gold[i + 5] == fact
        )
        for i in range(0, n, 8)
    ):
        raise ValueError("Unexpected supervised actions")
    hits = [v == y for v, y in zip(current, gold, strict=True)]

    def both(*steps):
        return sum(all(hits[i + j] for j in steps) for i in range(0, n, 8))

    return [
        both(4),
        both(6),
        both(4, 6),
        sum(v == fact for v in current[4::8]),
        both(0),
        both(3),
        both(0, 3),
        both(2, 5),
        both(0, 3, 2, 4, 5, 6),
    ]


def score(ref, data, gold):
    table.validate(data, 256, (*MODES, "runtime"))
    if len(ref) != 256 or len(gold) != 64:
        raise ValueError("Wrong comparison")
    lost = {i for i, q in enumerate(ref) if data[BASE][i] != q}

    def commands(m):
        return {i for i, q in enumerate(gold) if m[192 + i] == q}

    orig = commands(data[BASE])
    missed = commands(ref) - orig
    scores = {}
    for arm, z in data.items():
        matching = {i for i, q in enumerate(ref) if z[i] == q}
        solved = commands(z)
        scores[arm] = [
            len(matching),
            len(lost & matching),
            len(set(range(256)) - lost - matching),
            len(solved),
            len(solved & missed),
            len(orig - solved),
            sum(a != b for a, b in zip(z, data[BASE], strict=True)),
        ]
    passed = []
    for col, denom in ((1, len(lost)), (4, len(missed))):
        gain = scores[FULL][col]
        passed.append(
            None if not denom else (2 * gain >= denom and gain > scores[SHIFT][col])
        )
    return {
        "scores": scores,
        "lost": [len(lost), len(missed)],
        "tests": [*passed, scores[FULL][5] == 0],
    }


def summary(ids):
    full = read(table.DONE)["data"]["ids"]["full"][-256:]
    return score(full, ids, table.labels()[1])


def checked(k, arm, file=None):
    data = c.load(file or marker(k, arm), config(k, arm))
    table.validate({"fit": data["fit"]}, 128, ("fit",))
    if data["summary"] != summary(data["ids"]):
        raise ValueError("Different action accounting")
    return data


def combine(base, missing):
    import numpy as np

    if len(base) != 256 or base.shape != missing.shape or base.ndim != 2:
        raise ValueError("Different read shapes")
    shuffled = np.roll(missing.reshape(4, 64, -1), 1, axis=1).reshape(base.shape)
    return {BASE: base, FULL: base + missing, SHIFT: base + shuffled}


def project(gg, model, x, y, j):
    import numpy as np

    source = table.matrix(gg, c.BASE, p.FULL)
    target = table.matrix(gg, model, p.WIDTH)
    out = table.Winners(256, MODES)
    cut = slice(j * p.CUT, (j + 1) * p.CUT)
    for start in range(0, table.VOCAB, table.BLOCK):
        weights = table.rows(gg, source, start, p.FULL)
        tiny = table.rows(gg, target, start, p.WIDTH)
        if not np.array_equal(tiny, p.keep(weights, 1, j)):
            raise ValueError("Wrong rows in stored table")
        base = x @ tiny.T
        missing = y[:, cut] @ weights[:, cut].T
        for arm, scores in combine(base, missing).items():
            out.add(arm, start, scores)
    return out.finish()


def run(k, arm):
    import bit_tensors

    dest = marker(k, arm)
    if dest.exists():
        return checked(k, arm)
    cfg = config(k, arm)
    table.checked()
    c.checked()
    c.verify_source()
    path.checked(k, arm)
    path.trials.verify(k, arm)
    model = path.trials.paths(k, arm)[0]
    gg = bit_tensors.library()
    y, _ = table.final(c.BINARY, path.N, c.trace.STRIDE, p.FULL)
    x, actual = table.final(
        path.marker(k, arm).with_suffix(".bin"), path.N, path.STRIDE, p.WIDTH
    )
    ids = project(gg, model, x[-256:], y[-256:], p.EXPECTED[k])
    ids["runtime"] = actual[-256:].tolist()
    out = summary(ids)
    if config(k, arm) != cfg:
        raise ValueError("Changed trajectory")
    c.save(
        dest,
        cfg,
        {"summary": out, "ids": ids, "fit": actual[384:512].tolist()},
        lambda file: checked(k, arm, file),
    )
    print("Verified native readout", k, arm, out["tests"], flush=True)


def report():
    if not table.DONE.exists():
        return []
    parent = table.checked()["ids"]
    gold = table.labels()
    cards = []

    def append(label, which, v):
        cards.append(row(label, ("fit", "check")[which], *supplied(v, gold[which])))

    for key in ("full", "11", "4"):
        for i, where in enumerate((slice(384, 512), slice(704, 768))):
            append(key, i, parent[key][where])
    results, tests = [], []
    for k in fold.LAYOUTS:
        for arm in ARMS:
            if not marker(k, arm).exists():
                continue
            d = checked(k, arm)
            tag = f"{p.EXPECTED[k]} / {arm}"
            scores = d["summary"]["scores"]
            for m in (*MODES, "runtime"):
                results.append(row(tag, m, *scores[m]))
            tests.append(
                row(
                    tag,
                    *d["summary"]["lost"],
                    *(
                        "—" if a is None else "yes" if a else "no"
                        for a in d["summary"]["tests"]
                    ),
                )
            )
            append(tag, 0, d["fit"])
            append(tag, 1, d["ids"]["runtime"][-64:])
    lines = [
        CARD
        + " [Compare evidence placement on the same questions](ACTIVATIONS.md#does-the-source-of-a-correct-card-change-the-next-request). Fit covers sixteen questions and Check covers eight. Full is the intact model. A group number alone omits only the final columns. Named fits use the actual native trajectory. Counts are correct first tokens except Repeat, where the model unnecessarily asked for the supplied card.",
        "",
        "| File | Split | Web supplied | Web returned | Both web | Repeat | Verdict supplied | Verdict returned | Both verdicts | Both missing-card | All six |",
        "|---|---|" + "---:|" * 9,
        *cards,
        "",
    ]
    if not results:
        return lines
    return [
        *lines,
        START
        + " [Cross the saved native state with the intact model's exact missing contribution](ACTIVATIONS.md#how-much-of-the-damage-happens-at-the-final-vocabulary-projection). Match compares all 256 vocabulary winners with the intact double precision readout. Action compares 64 supplied histories with expected first tokens. Recovered counts originally missing matches or originally lost correct actions, relative to Retained. Lost includes any previously correct action displaced. Changed compares every winner with Retained. Runtime is the real GPU output. Restored and Shifted use the donor.",
        "",
        "| Cut / fit | Readout | Match | Recovered | Lost | Action | Recovered | Lost | Changed |",
        "|---|---|" + "---:|" * 7,
        *results,
        "",
        "Before is the primary test. The first two checks require recovering half the listed deficit and beating the shifted control. The third requires preserving every correct first action. A dash marks an empty deficit.",
        "",
        "| Cut / fit | Disagree | Missing actions | Match | Action | No losses |",
        "|---|---:|---:|---|---|---|",
        *tests,
        "",
    ]


def jobs():
    from campaign import Work

    yield from table.jobs()
    for arm in ARMS:
        for k in fold.LAYOUTS:
            yield Work(
                "stream-readout-" + k + "-" + arm,
                marker(k, arm),
                (
                    "flock",
                    ".local/action-fit.lock",
                    "./run-block-cut",
                    "--stream-readout",
                    k,
                    arm,
                ),
                (table.DONE, path.marker(k, arm)),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
