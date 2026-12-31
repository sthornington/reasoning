"""Measure leakage to alternative answer codes under stored gain edits."""

import math
from pathlib import Path
from statistics import mean

import dense_switch_fit as f
import dense_switch_report as summary
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

s, c, r, j = f.s, f.c, f.r, f.j
old = r.origin
SCRIPT = Path(__file__)
DONE = s.ROOT / "shifts.json"
START = "**Does a constant shift explain the changes on new letter codes?**"
DIRECTIONS = ("unchanged", "constant", "remainder", "full")


def config():
    return {
        "driver": checksum(SCRIPT),
        "panel": read(s.SEAL)["digest"],
        "models": read(c.READY)["digest"],
        "initial": read(r.marker(c.BASE))["digest"],
        "helpers": [checksum(x) for x in (f.SCRIPT, r.SCRIPT, f.solver.SCRIPT)],
    }


def checked(file=DONE):
    doc = j.c.load(file, config())
    if set(doc) != set(c.MODES):
        raise ValueError("Missing earlier files")
    for changes in doc.values():
        if len(changes) != r.TOTAL or not all(math.isfinite(x) for x in changes):
            raise ValueError("Incomplete changes")
    return doc


def measure():
    import numpy as np

    import bit_tensors

    if DONE.exists():
        return checked()
    gg = bit_tensors.library()
    src = c.model(c.BASE)
    if checksum(src) != c.identity(c.BASE)["model"]:
        raise ValueError("Wrong model")
    r.checked(c.BASE, verify=True)
    stored = f.solver.checked(verify=True)
    gain, pos = f.g.gain(gg, src)
    table = f.g.tab.matrix(gg, src, f.g.WIDTH)
    heads = gg.dequantize(
        table.data.reshape(f.g.tab.VOCAB, -1)[list(f.TOKENS)], table.tensor_type
    ).astype(float)
    contrast = heads[::2] - heads[1::2]
    states = f.states(r.marker(c.BASE).with_suffix(".bin"), r.TOTAL, r.REPEATS)
    variants = np.array(
        [int(q.code != "word") for qs in s.study().values() for q in qs]
    )
    out = {}
    for m in c.MODES:
        if checksum(c.model(m)) != stored["files"][m]:
            raise ValueError("Unknown edit")
        current, offset = f.g.gain(gg, c.model(m))
        if offset != pos:
            raise ValueError("Changed file layout")
        z = current.astype(float) / gain - 1
        delta = (states * z) @ contrast.T
        out[m] = delta[np.arange(r.TOTAL), variants].tolist()
    j.c.save(DONE, config(), out, checked)
    print("Verified", len(out), "physical changes on", r.TOTAL, "prefixes", flush=True)


def split(qs, held, shifts):
    if len(qs) != r.N or len(held) != r.TOTAL - r.N or len(shifts) != r.TOTAL:
        raise ValueError("Wrong split")
    center = {
        k: mean(x for q, x in zip(qs, shifts[: r.N], strict=True) if q.code == k)
        for k in s.CODES
    }
    return [
        (0, center[q.code], x - center[q.code], x)
        for q, x in zip(held, shifts[r.N :], strict=True)
    ]


def agreement(qs, observed, original, before, after, code):
    ids = [i for i, q in enumerate(qs) if q.code == code]
    actual = {i for i in ids if observed[i] != original[i]}
    edits = {i for i in ids if before[i] != after[i]}
    good = {i for i in ids if observed[i] == after[i]}
    return [
        len(ids),
        len(good),
        len(actual),
        len(edits),
        len(actual & edits & good),
        len(edits - actual),
    ]


def report():
    if not DONE.exists():
        return []
    changes = checked()
    panel = s.study()
    qs = panel[s.TEST]
    stats = []
    scores = r.checked(c.BASE)["rows"][r.N :]
    margins = [
        x[4] - x[5] if q.code == "word" else x[0] - x[1]
        for q, x in zip(qs, scores, strict=True)
    ]

    def symbols(offsets):
        result = []
        for q, m, d in zip(qs, margins, offsets, strict=True):
            yes, no = s.CODES["word" if q.code == "word" else "ab"]
            result.append(yes if m + d > 0 or (m + d == 0 and q.code != "word") else no)
        return result

    def actual(m):
        return [z[1].strip().upper() if z[3] else "" for z in old.checked(m)["rows"]]

    previous = actual(c.BASE)
    initial = symbols([0] * len(qs))
    energy = []
    for label, delta in changes.items():
        observed = actual(label)
        parts = split(panel[s.TRAIN], qs, delta)
        for k in s.CODES:
            subset = [x for q, x in zip(qs, parts, strict=True) if q.code == k]
            ratio = sum(x[2] ** 2 for x in subset) / sum(x[3] ** 2 for x in subset)
            energy.append(
                row(
                    label,
                    k,
                    f"{subset[0][1]:.5g}",
                    f"{mean(x[3] for x in subset):.5g}",
                    f"{ratio:.5g}",
                )
            )
        for d, mode in enumerate(DIRECTIONS):
            output = symbols([z[d] for z in parts])
            fake = [
                [q.uid, y, 1, True, "direct"] for q, y in zip(qs, output, strict=True)
            ]
            pairs = summary.metrics(qs, fake)["all"][1]
            for code in s.CODES:
                stats.append(
                    row(
                        label,
                        mode,
                        code,
                        *agreement(qs, observed, previous, initial, output, code),
                        len(pairs[code]),
                    )
                )
    return [
        START
        + " [Diagnostic](ACTIVATIONS.md#is-the-answer-code-failure-a-constant-score-shift). The signs are YES minus NO and A minus B. BA uses B for an affirmative answer. Ratio divides held squared error from using the development mean by the squared size of the full predicted change.",
        "",
        *table("File/Code/Development mean/Held mean/Ratio", energy, 2),
        "Agreement compares the restricted prediction with the actual generated response after the edit. Actual and Predicted count changes from the respective unedited decisions. Matched requires a correct prediction of a changed response. False counts predicted changes on unchanged cases. Pairs require opposite decisions at a fixed code.",
        "",
        *table(
            "File/Shift/Code/Asked/Agreement/Actual/Predicted/Matched/False/Pairs",
            stats,
            3,
        ),
    ]


def job():
    from campaign import Work

    return Work(
        "forms-score-shift",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--forms-shift"),
        (old.marker(c.RESET), r.marker(c.BASE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        measure()
