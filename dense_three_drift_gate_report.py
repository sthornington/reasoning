"""Compare observed recipients with same-history and displaced control swaps."""

import dense_three_drift_gate as gate
import dense_three_span_report as span
from dense_channel_report import table
from followups import row

TITLE = "**Did attention compression change task detection or action selection?**"
CROSSES = ("Natural", "Detector", "Coordinate", "Both", "Shifted")


def milestones():
    yield gate.marker(gate.CUT)


def swap(recipient, donor, condition):
    if len(recipient) != len(donor) or len(recipient) % 10 or condition not in CROSSES:
        raise ValueError("Unmatched action histories")
    out = []
    for i, r in enumerate(recipient):
        j = i - i % 10 + (i + 5) % 10 if condition == "Shifted" else i
        d = donor[j]
        coord = d[0] if condition in ("Coordinate", "Both", "Shifted") else r[0]
        accept = d[1] if condition in ("Detector", "Both", "Shifted") else r[1]
        out.append(gate.choose(r, coord, accept))
    return out


def report():
    if not all(gate.marker(k).is_file() for k in gate.ARMS):
        return []
    states = {k: gate.checked(k) for k in gate.ARMS}
    qs = span.reference.exam()
    if len(qs) != 960 or any(q["state"] != i % 10 for i, q in enumerate(qs)):
        raise ValueError("Wrong evidence ordering")
    first = {k: gate.t.c.s.WORDS[k][0] for k in gate.t.e.TAGS}
    rows, opened = [], []
    for target, source in (gate.ARMS, gate.ARMS[::-1]):
        for i, label in enumerate(("Quakes", "Rain")):
            part = slice(480 * i, 480 * (i + 1))
            a, b = states[target][part], states[source][part]
            truth = [first[q["gold"].split()[0]] for q in qs[part]]
            natural = {j for j, v in enumerate(a) if v[3] == truth[j]}
            opened.append(
                row(
                    target,
                    label,
                    sum(v[1] for v in a),
                    sum(v[0] >= 0 for v in a),
                    sum(0 <= v[0] < 3 for v in a),
                    sum(v[1] and 0 <= v[0] < 3 for v in a),
                )
            )
            for condition in CROSSES:
                tokens = swap(a, b, condition)
                hit = {
                    j
                    for j, (v, t) in enumerate(zip(tokens, truth, strict=True))
                    if v == t
                }
                rows.append(
                    row(
                        target,
                        label,
                        condition,
                        len(hit),
                        len(hit - natural),
                        len(natural - hit),
                        sum(v != o[3] for v, o in zip(tokens, a, strict=True)),
                    )
                )
        a, b = states[target][960:], states[source][960:]
        for key, coord, det in (
            ("Natural", 0, 0),
            ("Detector", 0, 1),
            ("Coordinate", 1, 0),
            ("Both", 1, 1),
        ):
            changes = sum(
                gate.choose(x, y[0] if coord else x[0], y[1] if det else x[1]) != x[3]
                for x, y in zip(a, b, strict=True)
            )
            rows.append(row(target, "Short", key, "—", "—", "—", changes))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#did-attention-compression-change-task-detection-or-action-selection). Each domain contains 480 supplied histories. Enabled counts positive task detections. Selected counts all selected coordinates, including continuations. Opening counts selections of one of the three action coordinates. Active requires both opening and detection.",
        "",
        '<a id="did-attention-compression-change-task-detection-or-action-selection"></a>',
        "",
        *table("Recipient/Domain/Enabled/Selected/Opening/Active", opened, 2),
        "Correct first action tokens after exchanging detector or coordinate outputs with the other file. Shifted uses both from a different evidence state of the same question. Gains, losses and changes compare against the unmodified recipient. Short counts changes on 384 reasoning questions. Reinstating each original decision recovered every recorded first token. These exchanges can convey answer information and use both models.",
        "",
        *table("Recipient/Domain/Exchange/Correct/Gained/Lost/Changed", rows, 3),
    ]
