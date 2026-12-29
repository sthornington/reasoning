"""Summarize rounded weight distances and token tests without publishing trajectories."""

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
    ]
