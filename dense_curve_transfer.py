"""Evaluate the frozen 11-block choices on independent groups of input histories."""

import math
from pathlib import Path

import dense_curve_pack as pack
from binding_portable import checksum
from followups import row
from width_study import read

r, p, audit = pack.rank, pack.parts, pack.audit
DONE = pack.ROOT / "transfer.json"
ALL = "all"
FILES = (*pack.ARMS, ALL)
CONTROLS = (pack.STANDARD, pack.RANDOM, pack.ORDINARY)
SETS = ("fit", "reserved", "new", "reworded")
START = "**Do eleven blocks reconstruct the response at new stations?**"


def config():
    return {
        "study": checksum(Path(__file__)),
        "selector": checksum(Path(pack.__file__)),
        "choices": read(pack.DONE)["digest"],
        "sources": [audit.config(panel) for panel in audit.PANELS],
    }


def relative(columns, target, choices):
    import numpy as np

    if (
        target.ndim != 1
        or columns.ndim != 2
        or len(target) != len(columns)
        or len(target) % 8
    ):
        raise ValueError("Wrong projection dimensions")
    norm = (target.reshape(8, -1) ** 2).sum(1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Empty station")
    out = []
    for choice in choices:
        errors = ((columns[:, choice].sum(1) - target).reshape(8, -1) ** 2).sum(1)
        out.append(np.r_[errors.sum() / norm.sum(), errors / norm])
    result = np.stack(out)
    if not np.isfinite(result).all():
        raise ValueError("Invalid ratio")
    return result


def wins(a, b, mean):
    if mean:
        return sum(a) < sum(b)
    return a[0] < b[0] and a[1] < b[1]


def evaluate(scores):
    comp = scores[pack.JOINT]
    summary = []
    passed = True
    for control in CONTROLS:
        results = [
            wins(a, b, control == pack.ORDINARY)
            for a, b in zip(comp, scores[control], strict=True)
        ]
        summary.append(sum(results[1:]))
        passed = passed and results[0] and summary[-1] >= 6
    return summary, passed


def validate(data, records):
    if set(data) != set(SETS):
        raise ValueError("Wrong sets")
    for scores in data.values():
        if set(scores) != set(FILES) or any(
            len(xs) != 9
            or any(
                len(x) != 2 or not all(math.isfinite(z) and z >= 0 for z in x)
                for x in xs
            )
            for xs in scores.values()
        ):
            raise ValueError("Invalid reconstruction")
    for k in pack.ARMS:
        if any(
            abs(x - y) > 1e-9
            for x, y in zip(records[k]["loss"], data["fit"][k][0], strict=True)
        ):
            raise ValueError("Different fitting scores")
    return data


def checked(path=DONE):
    return validate(p.c.load(path, config()), pack.checked())


def run():
    import numpy as np

    import bit_tensors

    if DONE.exists():
        return checked()
    cfg = config()
    records = pack.checked()
    choices = [records[k]["keep"] for k in pack.ARMS] + [list(range(pack.COUNT))]
    data = {}
    for panel in audit.PANELS:
        audit.checked(panel)
        inputs = p.direct.source(panel).data.checked()
        states = np.memmap(p.trace(panel), mode="r", dtype=audit.layout(), shape=(p.N,))
        _, files, _ = p.setup(panel)
        digits, w = r.projection(bit_tensors.library(), *files)
        for part in (0, 1):
            label = SETS[len(data)]
            ids = r.m.group(inputs, part, "same")
            if len(ids) != 128 or [inputs[i][0] for i in ids] != [
                8 * part + i // 16 for i in range(128)
            ]:
                raise ValueError("Unmatched station order")
            values = np.stack(
                [
                    relative(*pack.design(states, ids, digits, w, k), choices)
                    for k in (False, True)
                ],
                axis=-1,
            )
            scores = {k: a.tolist() for k, a in zip(FILES, values, strict=True)}
            data[label] = scores
            print(
                label,
                evaluate(scores),
                {k: v[0] for k, v in scores.items()},
                flush=True,
            )
    validate(data, records)
    p.c.save(DONE, cfg, data, checked)


def report():
    if not DONE.exists():
        return []
    data = checked()
    rows = []
    summary = []
    for label in SETS:
        scores = data[label]
        for k in FILES:
            a, b = scores[k][0]
            rows.append(row(label, k, f"{a:.6f}", f"{b:.6f}", f"{(a + b) / 2:.6f}"))
        if label != "fit":
            counts, passed = evaluate(scores)
            summary.append(row(label, *counts, "yes" if passed else "no"))
    return [
        START
        + " [Evaluate the frozen layouts on Peak Joint’s original inputs](ACTIVATIONS.md#does-the-smaller-block-selection-generalize-on-unchanged-inputs). Each set contains eight stations. These are relative squared errors in the contribution to the ten centered digit scores. All reconstructs every block. The earlier layers still have their full Peak Joint widths in this calculation.",
        "",
        "| Set | Choice | Ordinary | Curve | Mean |",
        "|---|---|---:|---:|---:|",
        *rows,
        "",
        "Each count is the number of stations where Joint beats the named file. Against Standard and Random it must reduce both errors. Against Ordinary it must reduce their mean. Pass requires all three comparisons in the pooled set and at least six wins out of eight on each comparison.",
        "",
        "| Set | Standard | Random | Ordinary | Pass |",
        "|---|---:|---:|---:|---|",
        *summary,
        "",
    ]


def job():
    from campaign import Work

    return Work(
        "curve-transfer",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--curve-transfer"),
        (pack.DONE, *(audit.marker(k) for k in audit.PANELS)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
