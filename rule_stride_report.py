"""Summarize rounded weight distances and token tests without publishing trajectories."""

import random
from statistics import mean

import rule_stride as s
from followups import row

cpu = s.cpu


def compare(before, after):
    gains = [a[3] - b[3] for a, b in zip(before, after, strict=True)]
    return [
        len(gains) * s.p.SAMPLES,
        sum(int(v[2]) for v in after),
        f"{mean(v[3] for v in after):.6f}",
        f"{mean(gains):+.6f}",
        sum(x > 0 for x in gains),
        sum(x < 0 for x in gains),
        gains.count(0.0),
    ]


def paired(records):
    if "eighth-own" not in records:
        return []
    rows = []
    for label, data in records.items():
        if label == "eighth-own":
            continue
        gains = [
            a[3] - b[3]
            for a, b in zip(data[4:], records["eighth-own"][4:], strict=True)
        ]
        if len(gains) != 12:
            raise ValueError("Unpaired replay")
        rng = random.Random(81)
        draws = sorted(sum(rng.choices(gains, k=12)) / 12 for _ in range(10000))
        rows.append(
            row(
                label,
                f"{mean(gains):+.6f}",
                f"{draws[249]:+.6f} to {draws[9749]:+.6f}",
                sum(x > 0 for x in gains),
                sum(x < 0 for x in gains),
                gains.count(0),
            )
        )
    return [
        "For each comparison, positive gain means the fixed one-eighth Own edit has lower divergence than the reference on the twelve check questions. The descriptive 95% intervals resample whole families 10,000 times. They do not account for reuse of this panel or comparisons across edits.",
        "",
        "| Reference | Gain | 95% interval | Better | Worse | Tied |",
        "|---|---:|---|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not s.DONE.exists():
        return []
    rows = []
    for name, rec in s.checked()["files"].items():
        norms = [v[1] for v in rec["changes"]]
        error = max(v[2] for v in rec["changes"])
        rows.append(
            row(
                name,
                f"{s.SCALES[name][1]:+.3f}",
                f"{min(norms):.6f}",
                f"{max(norms):.6f}",
                f"{error:.3%}",
                f"{rec['bytes']:,}",
            )
        )
    header = [
        "### Did a smaller weight change help on the same arithmetic histories?",
        "",
        "The [strength comparison](ACTIVATIONS.md#did-the-four-layer-step-overshoot) changes only the second input factor at layers 20, 21, 22 and 24. Min and Max are the smallest and largest effective changes in Frobenius norm after saving. Error is the largest rounding error relative to the target change. The shared base uses 1,572,387,744 bytes.",
        "",
        "| File | Fraction | Min | Max | Error | Adapter bytes |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if not cpu.marker(s.PARENT).exists():
        return header + ["The independent CPU replay is pending.", ""]
    payload = cpu.selection()
    cpu.checked("during", payload=payload)
    records = {
        k: cpu.checked(k, payload=payload)
        for k in (*cpu.INITIAL[1:], *s.SCALES)
        if cpu.marker(k).exists()
    }
    scores = []
    for label, part in (("Selection", slice(0, 4)), ("Check", slice(4, None))):
        for name, values in records.items():
            scores.append(
                row(label, name, *compare(records[s.PARENT][part], values[part]))
            )
    return [
        *header,
        "The CPU runtime evaluates one question per arithmetic family, rotating through the four variants. Each model predicts at 24 positions on the same supplied history from Shield. Disagree counts different leading tokens from During. KL is mean divergence from During in nats per token. Gain is the reduction from Shield. Better, worse and tied count families. The question subset and inference engine differ from the earlier full panel. This is a follow-up on the same families. Independent problem solving is evaluated separately.",
        "",
        "| Split | File | Positions | Disagree | KL | Gain | Better | Worse | Tied |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
        *paired(records),
    ]
