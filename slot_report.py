"""Track the same teacher successes after permuting the surviving channels."""

import channel_slots as s
from followups import row


def local_change(candidate, reference):
    if len(candidate) != s.m.COUNT or len(reference) != s.m.COUNT:
        raise ValueError("Missing layers")
    result = []
    for i in (0, 2):
        wins = sum(a[i] < b[i] for a, b in zip(candidate, reference, strict=True))
        change = (
            1 - (sum(a[i] for a in candidate) / sum(b[i] for b in reference)) ** 0.5
        )
        result.extend((wins, f"{change:+.2%}"))
    return result


def error_geometry(layers):
    """Compute the signed inner product from the three measured squared norms."""
    import math

    packing, cut, combined, energy = map(sum, zip(*layers, strict=True))
    if min(packing, cut, combined, energy) <= 0:
        raise ValueError("Missing error component")
    interaction = combined - packing - cut
    cosine = interaction / (2 * math.sqrt(packing * cut))
    if abs(cosine) > 1 + 1e-6:
        raise ValueError("Incompatible projection errors")
    return [
        f"{cut / combined:.2%}",
        f"{packing / combined:.2%}",
        f"{interaction / combined:+.2%}",
        f"{cosine:+.5f}",
        sum(x + y > z for x, y, z, _ in layers),
    ]


def tools(n, mode):
    return tool_comparison(
        s.SIZES[n], [s.key(n, t) for t in s.METHODS], s.key(n, "anchor"), mode
    )


def tool_comparison(control, candidates, treatment, mode):
    import capacity_live as c

    g = c.g
    trials = [k for k in candidates if c.marker(k, mode).exists()]
    if not trials:
        return []

    def reference(k):
        if k in s.m.ALL:
            score, doc = c.checked(k, mode)
            seconds = sum(doc[key]["seconds"] for key in ("first", "second"))
            buffers = sum(doc["buffers"].values())
        else:
            first, a = g.t.checked(k, mode, keep_reading=True)
            second, b = g.checked(k, mode)
            score = {"first": first, "second": second}
            seconds = a["seconds"] + b["seconds"] if a else None
            buffers = max(sum(v["buffers"].values()) for v in (a, b)) if a else None
        return (*s.transfer.combined(score), seconds, buffers)

    searches, pairs, reading, _, _ = reference("teacher")
    compare, rows = [], []
    if control in s.m.ALL:
        ready = c.marker(control, mode).exists()
    else:
        ready = g.t.marker(control, mode).exists() and g.marker(control, mode).exists()
    values = {k: reference(k) for k in ([control, *trials] if ready else trials)}

    def label(k):
        return s.m.ALL.get(k, "Individual 2.69B")

    for k, (wins, both, reads, seconds, buffers) in values.items():
        rows.append(
            row(
                label(k),
                len(wins),
                len(searches & wins),
                len(searches - wins),
                len(pairs & both),
                len(reads),
                len(reading & reads),
                len(reading - reads),
                f"{seconds:.1f}",
                f"{buffers:,.1f}",
            )
        )
    if treatment in values:
        for k in values:
            if k == treatment:
                continue
            for field, task, ref in ((0, "Search", searches), (2, "Reading", reading)):
                before = values[k][field] & ref
                after = values[treatment][field] & ref
                compare.append(
                    row(
                        label(treatment),
                        label(k),
                        task,
                        len(before & after),
                        len(after - before),
                        len(before - after),
                        len(ref - before - after),
                    )
                )
    return [
        f"At {g.t.MODE[mode]} tokens per turn, the 120B teacher completed {len(searches)} of 192 searches, {len(pairs)} of 96 opposite-direction pairs and {len(reading)} of 48 readings. Retained and missed counts use those exact decisions across both catalogs. Time sums both batches without loading. Memory reports the larger buffer allocation.",
        "",
        "| File | Search | Retained | Missed | Pairs retained | Reading | Retained | Missed | Seconds | MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *(
            [
                "| Candidate | Reference | Test | Both | Gained | Lost | Neither |",
                "|---|---|---|---:|---:|---:|---:|",
                *compare,
                "",
            ]
            if compare
            else []
        ),
    ]


def report():
    import capacity_report as c

    result = s.report()
    if not result:
        return []
    for n, base in s.SIZES.items():
        if not s.done(n).exists():
            continue
        data = s.checked(n)
        files = data["files"]
        target = s.key(n, "anchor")
        result.extend(
            [
                "The combined squared error equals the cut and packing squared errors plus twice their inner product. The three shares below divide these terms by the combined squared error on identical layer inputs. A negative interaction means partial cancellation. Cosine compares the two errors across all layers and examples. Negative layers counts individual layers with partial cancellation.",
                "",
                "| File | Cut | Packing | Interaction | Cosine | Negative layers /26 |",
                "|---|---:|---:|---:|---:|---:|",
                *(
                    row(s.m.ALL.get(k, "Individual 2.69B"), *error_geometry(v["local"]))
                    for k, v in files.items()
                ),
                "",
                f"Compare {s.m.ALL[target]} with each reference on the same 32 premise pairs. Positive percentages mean lower error. Packing and Combined compare the same 26 layers. Final compares responses to altered premises. The descriptive 95% intervals use 10,000 paired resamples within task.",
                "",
                "| Candidate | Reference | Packing /26 | Reduction | Combined /26 | Reduction | Final /32 | Reduction | Interval |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *(
                    row(
                        s.m.ALL[target],
                        s.m.ALL.get(k, "Individual 2.69B"),
                        *local_change(files[target]["local"], files[k]["local"]),
                        *c.compare_errors(files[target]["losses"], files[k]["losses"]),
                    )
                    for k in (base, s.key(n, "fresh"), s.key(n, "random"))
                ),
                "",
            ]
        )
        for mode in c.c.TOOLS:
            result.extend(tools(n, mode))
    return result
