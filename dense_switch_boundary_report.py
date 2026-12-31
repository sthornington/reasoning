"""Separate premise classification, instruction polarity and the realized margin change."""

from collections import defaultdict
from math import sqrt

import dense_switch_repeat_trace as b
from dense_channel_report import table
from followups import row

x = b.x
START = "**What went wrong at equality?**"


def gap(q, z):
    return z[4] - z[5] if q.code == "word" else z[0] - z[1]


def score(q, u, arms):
    d = 1 if q.direction else -1
    target = b.a.f.response(q, q.answer)
    polarity = -1 if q.code == "ba" else 1
    first, second = u[1:3]
    product = first * second
    muted, pos, neg = (gap(q, arms[m]) for m in b.MODES)
    return [
        int(first * d * target > 0),
        int(second * d * polarity > 0),
        int(product * target * polarity > 0),
        int((pos - muted) * target * polarity > 0),
        int((pos - muted) * product > 0),
        int((muted - neg) * product > 0),
        (pos + neg - 2 * muted) ** 2,
        (pos - neg) ** 2,
    ]


def report():
    if not b.READY.is_file():
        return []
    vals = b.checked()
    native = {m: b.stage().checked(m, verify=True)["rows"] for m in b.ORDER}
    qs = x.panel().study()[b.s.TEST]
    stats = defaultdict(list)
    for i, (q, u) in enumerate(zip(qs, vals["scores"], strict=True)):
        arms = {m: v[i] for m, v in native.items()}
        stats[q.kind, q.side].append(score(q, u, arms))
    data = []
    for (k, side), rows in sorted(stats.items()):
        if len(rows) != 48:
            raise ValueError("Incomplete side")
        counts = list(map(sum, zip(*rows, strict=True)))
        ratio = sqrt(counts[-2] / counts[-1]) if counts[-1] else None
        data.append(
            row(
                k,
                ("below" if not side else "tie" if k == "equal" else "above"),
                len(rows),
                *counts[:-2],
                "—" if ratio is None else f"{ratio:.4f}",
            )
        )
    replay = []
    for m in (b.c.BASE, *b.MODES):
        out = x.student().checked(m)["rows"]
        a = native[b.c.BASE]
        z = native[m]
        pred = list(map(b.c.trace.winner, z))
        vocab = dict(zip(b.a.f.VOCAB, b.a.f.TOKENS, strict=True))
        replies = [vocab.get(v[1].upper().strip()) if v[3] else None for v in out]
        before = x.student().checked(b.c.BASE)["rows"]
        replay.append(
            row(
                m,
                vals["changed"].get(m, 0),
                sum(b.c.trace.winner(u) != i for u, i in zip(a, pred, strict=True)),
                sum(t[1] != v[1] for t, v in zip(before, out, strict=True)),
                sum(i != v for i, v in zip(pred, replies, strict=True)),
            )
        )
    return [
        START
        + " [Diagnostic](ACTIVATIONS.md#which-factor-fails-at-equality). First and Second count correct premise and instruction signs. Product requires the correct combined sign. Helpful counts changes from Muted to Positive in the correct direction. Forward and Reverse count changes in the direction predicted from the fitted product under each write direction. Asymmetry is the norm of the sum of the two changes divided by the norm of their difference.",
        "",
        *table(
            "Condition/Side/Asked/First/Second/Product/Helpful/Forward/Reverse/Asymmetry",
            data,
            2,
        ),
        "Compare each file with Eight. Input counts changed layer 23 inputs. Native counts changed unrestricted first-token winners in separate single-prompt runs. Server counts changed final replies in batch generation. Mismatch counts native winners that differ from the final symbol, including invalid outputs. The original file reproduced every native record after reload.",
        "",
        *table("File/Input/Native/Server/Mismatch", replay, 1),
    ]
