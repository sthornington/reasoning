"""Measure which half of the generation process changes the decision."""

import dense_scale_entry_groups as grouped
import dense_scale_transfer_report as scoring
import dense_scale_work_swap as w
from dense_channel_report import table
from followups import row

TITLE = "**Does the loss on less than follow the work or the reader?**"
A, B = w.FILES


def sample(name):
    i = w.PANELS.index(name)
    qs, _, ix = w.panel(name)
    src = w.fresh if i == 0 else w.fresh.prev
    all_rows = src.study().teacher().checked(w.t.s.TEST)["rows"]
    _, target = scoring.score(qs, [all_rows[v] for v in ix], w.KINDS)
    families = [sorted({q.group for q in qs if q.kind == kind}) for kind in w.KINDS]
    if list(map(len, families)) != [8, 8]:
        raise ValueError("Unexpected question groups")
    return qs, slice(i * w.N, (i + 1) * w.N), target, families


def hits(qs, rows, teacher):
    _, scores = scoring.score(qs, rows, w.KINDS)
    return split({k: v & scores[k] for k, v in teacher.items()})


def split(scores):
    pairs = scores["reversal"]
    return [
        scores["answer"],
        *({x for x in pairs if x[-1] == i} for i in (0, 1)),
        scores["both"],
        {(group,) for group in scores["complete"]},
    ]


def counts(sets):
    return [len(v) for v in sets]


def effects(metric):
    # First coordinate is the author of the work, second the reader.
    aa, ab, ba, bb = [metric[k] for k in ((A, A), (A, B), (B, A), (B, B))]
    return aa - ba, ab - bb, aa - ab, ba - bb


def passed(low, high):
    x, y, u, v = effects(low)
    p, q, _, _ = effects(high)
    return min(x, y) > 0 and x + y > abs(u + v) and x + y > p + q


def rate(rows):
    return [sum(r[2] for r in rows), sum(r[4] == "limit" for r in rows)]


def agreement(base, replay):
    if len(base) != len(replay) or any(
        a[0] != b[0] for a, b in zip(base, replay, strict=True)
    ):
        raise ValueError("Different prompts")
    return sum((a[1], a[3]) != (b[1], b[3]) for a, b in zip(base, replay, strict=True))


def results():
    w.checked(w.READ, w.c.RESET)
    free = {m: w.checked(w.WRITE, m) for m in w.FILES}
    read = {m: w.checked(w.READ, m) for m in w.FILES}
    baseline = w.fresh.study().student()
    ordinary, exchange, changes, checks, details = [], [], [], [], []
    for name in w.PANELS:
        qs, part, target, families = sample(name)
        ordinary.append(row(name, "120B", *counts(split(target)), "–", "–"))
        cells = {}
        mismatch = []
        for m in w.FILES:
            own = free[m]["rows"][part]
            kept = hits(qs, own, target)
            ordinary.append(row(name, m, *counts(kept), *rate(own)))
            source = read[m]["rows"]
            error = agreement(own, source[m][part])
            mismatch.append(error)
            native = "–"
            if name == w.PANELS[0]:
                original = baseline.checked(w.c.BASE if m == A else B, w.t.LONG)["rows"]
                native = agreement([original[i] for i in w.panel(name)[2]], own)
            checks.append(
                row(name, m, native, error, sum(not p for p in free[m]["work"][part]))
            )
            for origin in (w.NONE, A, B):
                cell = cells[origin, m] = hits(qs, source[origin][part], target)
                exchange.append(row(name, origin, m, *counts(cell)))
        maps = [{key: len(r[k]) for key, r in cells.items()} for k in (1, 2)]
        for direction, index in (("less", 1), ("at least", 2)):
            for changed, key0, key1 in (
                ("work", (A, A), (B, A)),
                ("work", (A, B), (B, B)),
                ("reader", (A, A), (A, B)),
                ("reader", (B, A), (B, B)),
            ):
                first, second = (cells[k][index] for k in (key0, key1))
                groups = grouped.change(families, second, first, split(target)[index])
                delta, lo, hi = grouped.describe(groups)[-3:]
                if delta != len(first) - len(second):
                    raise ValueError("Different pairing")
                changes.append(
                    row(
                        name,
                        direction,
                        changed,
                        key0[1 if changed == "work" else 0],
                        len(first),
                        len(second),
                        len(first - second),
                        len(second - first),
                        delta,
                        lo,
                        hi,
                    )
                )
        a, b, u, v = effects(maps[0])
        p, q, _, _ = effects(maps[1])
        details.append(
            row(
                name,
                (a + b) / 2,
                (u + v) / 2,
                (p + q) / 2,
                "pass" if passed(*maps) else "fail",
                sum(mismatch),
            )
        )
    return ordinary, exchange, changes, checks, details, free, read


def report():
    if not w.marker(w.READ, w.c.RESET).is_file():
        return []
    ordinary, exchange, changes, checks, details, free, read = results()
    cost = []
    for kind, docs in (("independent", free), ("three read conditions", read)):
        for m, doc in docs.items():
            cost.append(
                row(
                    kind,
                    m,
                    f"{doc['seconds']:.2f}",
                    f"{sum(doc['buffers'].values()):.2f}",
                )
            )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#did-the-signed-edit-change-the-work-or-the-reader). Signed is the panel where the asymmetry was found. Confirm uses 16 other problems from a previous study. For each panel the two student files independently answer 192 questions with a 768-token allowance. The counts are successes shared with the local 120B teacher. Less and At least require both premises. Four requires both instructions and Twelve requires all three answer codes as well.",
        "",
        *table(
            "Panel/File/Answers/Less/At least/Four/Twelve/Tokens/Limits", ordinary, 2
        ),
        "Controls count differences in final answers including completion status. Full compares with the earlier 384-question batch. Replay compares independent generation with the same reader supplied its own work. Empty counts cases with zero work tokens. Reopening Zero reproduced all three read conditions.",
        "",
        *table("Panel/File/Full/Replay/Empty", checks, 2),
        "Forced histories. A reader sees the original question and either no work or the work from that same question. The final answer gets 24 tokens. These are diagnostic comparisons only.",
        "",
        *table("Panel/Work/Reader/Answers/Less/At least/Four/Twelve", exchange, 3),
        "Loss when switching from Zero to Copy on one side, averaged over the other side. Positive means fewer correct teacher reversals. The prediction requires a loss with both readers for Less, larger than the absolute average reader effect and larger than the work loss for At least. Disagree counts self-replay differences across both files.",
        "",
        *table("Panel/Less work/Less reader/At least work/Test/Disagree", details, 1),
        "The fixed column names the unchanged reader or author. Loss is before minus after. Low and High give central 95% ranges from resampling entire problems within each family.",
        "",
        *table(
            "Panel/Rule/Change/Fixed/Before/After/Lost/Gained/Loss/Low/High", changes, 4
        ),
        "Generation time and reported buffers across both panels.",
        "",
        *table("Run/File/Seconds/MiB", cost, 2),
    ]
