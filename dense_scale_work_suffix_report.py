"""Test whether one symbol in the supplied work determines the reported answer."""

from collections import defaultdict

import dense_scale_work_suffix as s
import dense_scale_work_swap_report as earlier
from dense_channel_report import table
from followups import row

w = s.w
TITLE = "**Can one answer symbol in the work reverse the decision?**"


def observed(x):
    return x[1].strip().upper() if x[3] else ""


def counts(qs, paths, rows, target):
    original = rows[s.UNCHANGED]
    flip = rows[s.FLIP]
    eligible = defaultdict(set)
    matched = follow = switched = lost = improved = 0
    for q, p, a, b in zip(qs, paths, original, flip, strict=True):
        if q.uid != a[0] or q.uid != b[0]:
            raise ValueError("Unmatched decision")
        loc = s.locate(q.code, p)
        if loc is None:
            continue
        _, label, other, _ = loc
        before, after = observed(a), observed(b)
        key = (q.group, q.code, q.direction)
        eligible[key].add(q.side)
        matched += 1
        follow += before == label
        switched += before == label and after == other
        lost += before == q.answer and after != q.answer
        improved += before != q.answer and after == q.answer
    pairs = {k for k, v in eligible.items() if v == {0, 1}} & target["reversal"]
    return [matched, follow, switched, lost, improved], pairs


def report():
    if not s.marker(s.c.RESET).is_file():
        return []
    s.checked(w.READ, s.c.RESET)
    decisions, paired, cost = [], [], []
    for reader in w.FILES:
        doc = s.checked(w.READ, reader)
        baseline = w.checked(w.READ, reader)["rows"][w.NONE]
        cost.append(
            row(reader, f"{doc['seconds']:.2f}", f"{sum(doc['buffers'].values()):.2f}")
        )
        for name in w.PANELS:
            qs, part, teacher, _ = earlier.sample(name)
            for author in w.FILES:
                paths = w.checked(w.WRITE, author)["work"][part]
                rows = {k: v[part] for k, v in doc["rows"][author].items()}
                vals, pairs = counts(qs, paths, rows, teacher)
                decisions.append(row(name, author, reader, *vals))
                held = [
                    earlier.scoring.score(qs, answers, w.KINDS)[1]["reversal"] & pairs
                    for answers in (baseline[part], *(rows[m] for m in s.ARMS))
                ]
                for i, label in enumerate(("less", "at least")):
                    allowed = {k for k in pairs if k[-1] == i}
                    paired.append(
                        row(
                            name,
                            author,
                            reader,
                            label,
                            len(allowed),
                            *(len(v & allowed) for v in held),
                        )
                    )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#is-the-answer-already-written-in-the-work). From the final two work tokens we took the last single-token symbol offered by the question. Matched counts eligible histories, Follow counts initial agreement with that symbol, and Switched requires following both the original and its replacement. Lost and Gained compare final correctness after flipping the symbol. Original replays and reloading Zero matched exactly.",
        "",
        *table("Panel/Author/Reader/Matched/Follow/Switched/Lost/Gained", decisions, 3),
        "Teacher premise reversals with a matching symbol on both sides. Empty gives the reader no work. Drop removes just the chosen token. Earlier symbols or other cues may remain. None of these supplied histories count as independent reasoning.",
        "",
        *table("Panel/Author/Reader/Rule/Eligible/Empty/Original/Flip/Drop", paired, 4),
        "Combined generation time and reported buffers across both authors, both panels and all three interventions.",
        "",
        *table("Reader/Seconds/MiB", cost, 1),
    ]
