"""Compare the rank-only change to generation on the same inputs."""

from collections import Counter

import dense_scale_factor_null as test
from dense_channel_report import table
from dense_scale_factor_report import name as site_name
from dense_switch_fit import response
from followups import row

d, tr = test.d, test.tr
TITLE = "**Where do the responses to an algebraically zero update first change?**"


def first(a, b, size):
    if len(a) != len(b) or size <= 0 or len(a) % size:
        raise ValueError("Invalid vector dimensions")
    if a == b:
        return None
    return next(
        i // size for i in range(0, len(a), size) if a[i : i + size] != b[i : i + size]
    )


def generation(panel, model, label):
    qs = tr.questions(panel)
    rows = model.stage(panel).checked(label)["rows"]
    out = []
    for q, (uid, answer, _, done, _) in zip(qs, rows, strict=True):
        if q.uid != uid:
            raise ValueError("Unmatched direct question")
        out.append(response(q, answer) if done else 0)
    return out


def sign(q, x):
    a, b = d.a.SYMBOLS[q.code]
    return int(x[a] > x[b]) - int(x[a] < x[b])


def report():
    z = test.stage()
    if not z.marker(test.c.RESET).is_file():
        return []
    z.checked(test.c.RESET, verify=True)
    baseline = z.checked(test.c.BASE, verify=True)["rows"]
    null = z.checked(d.ZERO, verify=True)["rows"]
    width = d.p.VEC.size
    n = 0
    records, changes = [], []
    with (
        d.p.trace(d.SOURCE).open("rb") as old,
        z.marker(d.ZERO).with_suffix(".bin").open("rb") as new,
    ):
        for panel, ids in tr.inputs().items():
            depth = Counter()
            logits = 0
            for i in range(n, n + len(ids)):
                depth[first(old.read(53 * width), new.read(53 * width), width)] += 1
                logits += old.read(test.c.trace.REC.size) != new.read(
                    test.c.trace.REC.size
                )
            for k in sorted(depth, key=lambda k: 53 if k is None else k):
                records.append(
                    row(panel, "identical" if k is None else site_name(k), depth[k])
                )
            if panel in d.p.PANELS:
                qs = tr.questions(panel)
                a = generation(panel, test.t.source, d.SOURCE)
                b = generation(panel, test.t, d.ZERO)
                server = {k for k in range(len(qs)) if a[k] != b[k]}
                native = {
                    k
                    for k, q in enumerate(qs)
                    if sign(q, baseline[n + k]) != sign(q, null[n + k])
                }
                matched = sum(
                    (a[k], b[k])
                    == (sign(qs[k], baseline[n + k]), sign(qs[k], null[n + k]))
                    for k in server & native
                )
                changes.append(
                    row(
                        panel,
                        len(qs),
                        logits,
                        len(native),
                        len(server),
                        len(server & native),
                        matched,
                    )
                )
            n += len(ids)
    if n != tr.TOTAL:
        raise ValueError("Missing replay")
    return [
        TITLE
        + " [Design](ACTIVATIONS.md#can-the-execution-change-be-localized-when-the-written-update-is-zero). Counts locate the first difference in the bytes of the last-position state. Identical means all 53 sites matched. The final reload must reproduce the entire original capture.",
        "",
        *table("Panel/First different site/Histories", records, 2),
        "Logits counts any difference in the ten stored output statistics. Native counts changes of sign between the offered symbols, with ties a separate state. Server counts changes in the generated answers. Common requires the same question to change in both. Matched also requires the same original and new choices.",
        "",
        *table("Panel/Asked/Logits/Native/Server/Common/Matched", changes, 1),
    ]
