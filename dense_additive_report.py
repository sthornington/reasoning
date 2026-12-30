"""Report isolated rank-one contributions without using a donor at evaluation time."""

import dense_additive_trial as a
from followups import row

t, r = a.t, a.r
PANELS = ("Recent", "Earlier", "Irrelevant", "Documents")
PARTS = (128, 128, 128, 128, 64, 256)


def hits(items, rows):
    if len(rows) != sum(PARTS) or len(items) != len(rows):
        raise ValueError("Incomplete evaluation")
    good = {
        i
        for i, (q, (_, _, s)) in enumerate(zip(items, rows, strict=True))
        if (s[0] >= s[1]) == q.yes
    }
    return [
        good.intersection(range(l, h))
        for l, h in ((0, 256), (256, 512), (512, 576), (576, 832))
    ]


def passes(results, actions):
    for j, score in enumerate(results[a.EFFECT]):
        if not results[r.PAD][j] <= score:
            return False
        if j != 2 and any(
            len(score) <= len(results[k][j])
            for k in (r.PAD, r.EFFECT, a.ANSWER, a.REVERSE)
        ):
            return False
    return all(
        actions[r.PAD][name] <= actions[a.EFFECT][name]
        for name in ("search", "reading")
    )


def report():
    if not a.marker(a.EFFECT).exists():
        return []
    items = t.v.v.earlier.rows() + t.challenge()
    results = {}
    actions = {}
    details = []
    cal = []
    meta = a.files()
    for k in (r.PAD, r.EFFECT, r.ZERO, *a.ORDER):
        old = k in (r.PAD, r.EFFECT, r.ZERO)
        if not old and not a.marker(k).is_file():
            break
        doc = t.checked(k) if old else a.verified(k)
        current = hits(items, doc["rows"])
        results[k] = current
        for name, ok, prev in zip(PANELS, current, results[r.PAD], strict=True):
            details.append(row(k, name, len(ok), len(ok - prev), len(prev - ok)))
        cal.append(
            row(
                k,
                *(len(v) for v in current),
                f"{doc['seconds']:.2f}",
                f"{meta[k]['error']:.6f}" if k in meta else "—",
            )
        )
    lines = [
        "### What happened when the student's original margin was left in place?",
        "",
        "The [file intervention](ACTIVATIONS.md#did-subtracting-the-old-preference-cause-the-damage) subtracts the Zero row from Effect or Answer. Opposite reverses the isolated Effect row. Half retains half the correction toward a tie. All files retain the search adapter. Timing includes loading and all 832 immediate decisions. Error is the relative norm of the additional rounding change.",
        "",
        "| File | Recent /256 | Earlier /256 | Irrelevant /64 | Documents /256 | Seconds | Error |",
        "|---|" + "---:|" * 6,
        *cal,
        "",
        "| File | Panel | Right | Gained vs Pad | Lost vs Pad |",
        "|---|---|---:|---:|---:|",
        *details,
        "",
    ]
    if r.RESET in results:
        lines.extend(["Restoring Pad reproduced all 832 original score vectors.", ""])
    if not a.marker(a.EFFECT, True).exists():
        return lines
    lines.extend(
        [
            "| File | Search /192 | Gained | Lost | Reading /48 | Gained | Lost |",
            "|---|" + "---:|" * 6,
        ]
    )
    for k in results:
        if k in (r.PAD, r.EFFECT, r.ZERO):
            current = a.v.checked(k)
        elif a.marker(k, True).exists():
            current = a.checked(k)
        else:
            break
        actions[k] = current
        cols = []
        for name in ("search", "reading"):
            x, y = current[name], actions[r.PAD][name]
            cols.extend((len(x), len(x - y), len(y - x)))
        lines.append(row(k, *cols))
    lines.append("")
    if r.RESET in actions:
        status = "passed" if passes(results, actions) else "failed"
        lines.extend(
            [
                f"The isolated effect {status} the decision and action screen. Restoring Pad reproduced all catalog actions.",
                "",
            ]
        )
    return lines
