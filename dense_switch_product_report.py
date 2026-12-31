"""Report the fixed, two-symbol diagnostic separately from actual decoding."""

import dense_switch_product as p
import dense_switch_report as w
from dense_channel_report import table
from followups import row

s = p.s
START = "**Can two directions express the decision?**"


def decode(qs, values, m):
    a, b = {"direct": (0, 0), "product": (1, 2), "reversed": (3, 4)}[m]
    rows = []
    for q, v in zip(qs, values, strict=True):
        y = v[a] * v[b] if a else v[0]
        left, right = ("YES", "NO") if q.code == "word" else ("A", "B")
        rows.append(
            [q.uid, left if y > 0 else right if y < 0 else "", 1, True, "reader"]
        )
    return w.metrics(qs, rows)


def factors(qs, vals, kind):
    n = first = second = both = 0
    for q, v in zip(qs, vals, strict=True):
        if q.kind != kind:
            continue
        d = 1 if q.direction else -1
        a = v[1] * d * p.f.response(q, q.answer) > 0
        b = v[2] * d * (-1 if q.code == "ba" else 1) > 0
        n += 1
        first += a
        second += b
        both += a and b
    return [n, first, second, both, n - first - second + both]


def report():
    if not p.READY.exists():
        return []
    d = p.checked()
    qs = s.study()[s.TEST]
    pick = d["pick"]
    cv = [row(m, k, *d["folds"][k][m]) for m, k in pick.items()]
    physical = w.metrics(qs, p.r.origin.checked(p.c.BASE)["rows"])
    teacher = None
    if p.f.teacher.marker(s.TEST).exists():
        teacher = w.metrics(qs, p.f.teacher.checked(s.TEST)["rows"])
    comparison = []
    retention = []
    changes = []
    for k in sorted(set(pick.values())):
        vals = d["results"][str(k)]["scores"]
        for m in p.METHODS:
            data = decode(qs, vals, m)
            for family, (stats, pairs) in data.items():
                comparison.append(
                    row(
                        m,
                        k,
                        "yes" if pick[m] == k else "no",
                        family,
                        stats[0],
                        *stats[3:],
                    )
                )
                if k != pick[m]:
                    continue
                for code in ("letters", "both"):
                    before = physical[family][1][code]
                    after = pairs[code]
                    changes.append(
                        row(
                            m,
                            family,
                            code,
                            len(before),
                            len(after),
                            len(after & before),
                            len(after - before),
                            len(before - after),
                        )
                    )
                    if teacher:
                        gold = teacher[family][1][code]
                        retention.append(
                            row(
                                m,
                                family,
                                code,
                                len(gold),
                                *w.earlier.retained(before, after, gold),
                            )
                        )
    factors_at = d["results"][str(pick["product"])]["scores"]
    lines = [
        START
        + " [Selection and controls](ACTIVATIONS.md#can-the-gated-feed-forward-branch-express-a-comparison-more-easily-as-a-product). These readers operate on one prompt at a time and choose between two tokens. Layers were selected on eight held-group folds within development. The first table shows those selection scores.",
        "",
        *table("Reader/Layer/Complete/Letters/Right", cv, 1),
        "Held comparisons at all three selected layers. Only rows marked yes use that reader’s selected layer. Pooled excludes switches. Complete requires all twelve outputs, Letters requires opposite questions under both letter assignments, and Both also requires the written verdicts.",
        "",
        *table(
            "Reader/Layer/Selected/Family/Asked/Right/Word/AB/BA/Letters/Both/Complete",
            comparison,
            4,
        ),
        "Product at its chosen layer. First is the premise factor. Second combines question direction and letter assignment. When both signs are wrong their product can still be correct.",
        "",
        *table(
            "Family/Asked/First/Second/Both right/Both wrong",
            [row(k, *factors(qs, factors_at, k)) for k in s.KINDS],
            1,
        ),
        "Changes relative to the unrestricted unedited 2.98B student. The reader has the advantage of a two-token choice.",
        "",
        *table("Reader/Family/Code/Before/After/Both/Gained/Lost", changes, 3),
    ]
    if retention:
        lines += [
            "On complete pairs solved by the 120B teacher, compare the unedited student with each restricted reader. The teacher has a longer allowance.",
            "",
            *table(
                "Reader/Family/Code/Teacher/Before/After/Both/Gained/Lost/Neither",
                retention,
                3,
            ),
        ]
    return lines
