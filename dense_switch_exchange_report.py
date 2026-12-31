"""Measure transfer of premise information separately from correctness."""

from collections import defaultdict

import dense_switch_exchange as x
from dense_channel_report import table
from followups import row

s = x.s
TOKENS = dict(
    zip(
        ("A", "B", "C", "D", "YES", "NO", "FACT", "WEB"),
        x.c.trace.x.TARGETS,
        strict=True,
    )
)
START = "**Where do the new premises affect decisions?**"


def margin(q, z):
    if q.code == "word":
        return z[4] - z[5]
    if q.code == "ab":
        return z[0] - z[1]
    if q.code == "ba":
        return z[1] - z[0]
    raise ValueError("Unexpected code")


def measure(group, arm):
    distance = residual = 0.0
    before = after = gained = lost = donor = 0
    for q, z in group:
        origin, target, swap = z["other"], z["target"], z[arm]
        delta = margin(q, target)
        distance += (margin(q, origin) - delta) ** 2
        residual += (margin(q, swap) - delta) ** 2
        expected = TOKENS[q.answer]
        left, right = (x.c.trace.winner(v) == expected for v in (origin, swap))
        before += left
        after += right
        gained += right and not left
        lost += left and not right
        donor += x.c.trace.winner(target) == expected
    ratio = residual / distance if distance else None
    return ratio, before, after, gained, lost, donor


def compare(qs, scores):
    pairs = x.partners(qs)
    groups = defaultdict(list)
    for p, z in zip(pairs, scores, strict=True):
        q = qs[p]
        groups[q.kind, q.code].append((q, z))
    if len(groups) != 12 or {len(a) for a in groups.values()} != {32}:
        raise ValueError("Missing premise groups")
    return {
        k: {
            (layer, part): measure(group, f"{layer}-{part}")
            for layer in x.base.LAYERS
            for part in ("prefix", "suffix")
        }
        for k, group in sorted(groups.items())
    }


def crossing(data):
    out = set()
    for key, part in data.items():
        u, v, w, y = (part[k, p][0] for k in (8, 14) for p in ("prefix", "suffix"))
        if None not in (u, v, w, y) and u < v and y < w:
            out.add(key)
    return out


def report():
    qs = None
    counts, detail, passed = [], [], {}
    for m in x.ORDER:
        if not x.marker(m).exists():
            continue
        if qs is None:
            qs = s.study()[s.TEST]
        doc = x.checked(m, verify=True)
        data = compare(qs, doc["scores"])
        hits = passed[m] = crossing(data)
        counts.append(
            row(
                m,
                len(data),
                len(hits),
                sum(k[1] == "word" for k in hits),
                sum(k[1] == "ab" for k in hits),
                sum(k[1] == "ba" for k in hits),
                f"{doc['seconds']:.2f}",
            )
        )
        for (family, code), part in data.items():
            for (layer, scope), (ratio, *stats) in part.items():
                detail.append(
                    row(
                        m,
                        family,
                        code,
                        layer,
                        scope,
                        "—" if ratio is None else f"{ratio:.5f}",
                        *stats,
                    )
                )
    if not counts:
        return []
    common = []
    if all(m in passed for m in x.ORDER[:2]):
        n = len(passed[x.ORDER[0]] & passed[x.ORDER[1]])
        common = [
            f"The same {n} of 12 combinations passed at both unedited widths.",
            "",
        ]
    return [
        START
        + " [Premise exchange protocol](ACTIVATIONS.md#does-the-changed-premise-reach-the-answer-through-the-same-blocks). A combination passes if the prefix leaves less error at layer 8 and the suffix leaves less at 14. Each combination covers 16 premise pairs in both directions. Prefix includes the last changed token. Tests include exact full replacement, self replacement, reversal, replay and rollback.",
        "",
        *table("File/Combinations/Passed/Word/AB/BA/Seconds", counts, 1),
        *common,
        "Error measures squared distance to the donor’s score difference relative to the original distance, summed over the 32 directed exchanges. All correctness counts use the answer to the donor problem, including the unchanged recipient in Before. The winner can be any token in the vocabulary. Gains and losses compare each partial exchange with Before. Donor measures performance on the actual changed prompt.",
        "",
        *table(
            "File/Family/Code/Layer/Positions/Error/Before/After/Gained/Lost/Donor",
            detail,
            3,
        ),
    ]
