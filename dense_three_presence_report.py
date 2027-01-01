"""Separate the causal role of evidence margins from autonomous performance."""

import dense_three_compare_report as earlier
import dense_three_presence_probe as probe
import dense_three_presence_split as split
import dense_three_space_audit as space_audit
import dense_three_span_report as span
from dense_channel_report import table
from followups import row

x, e, d, t = probe.trial, probe.e, probe.d, probe.t
TITLE = "**Do evidence scores tell the model when it can answer?**"
PAIRS = (
    (1, 4, "Card appears"),
    (4, 5, "Measurement corrected"),
    (6, 7, "Correction after lookup"),
    (1, 2, "Still missing card"),
)


def milestones():
    yield e.READY
    yield probe.READY
    yield x.sessions().marker(e.RESET)
    yield x.stage().marker(e.RESET)
    yield split.sessions().marker(split.RESET)
    yield split.stage().marker(split.RESET)


def label(token):
    for i, tag in enumerate(t.e.TAGS):
        if token == d.c.s.WORDS[tag][0]:
            return min(i, 2)
    return -1


def decision(w, obs):
    a, b = obs[:2]
    logits = [w[j] * a + w[j + 1] * b + w[j + 2] for j in (0, 3, 6)]
    return max(range(3), key=logits.__getitem__)


def patch(w, data, truth, a, b):
    if (
        len(data) != len(truth)
        or len(data) % 10
        or a == b
        or not (0 <= a < 10 and 0 <= b < 10)
    ):
        raise ValueError("Expected complete matched evidence histories")
    total = 0
    matches = [0, 0, 0]
    for start in range(0, len(data), 10):
        i, j = start + a, start + b
        p, q = data[i][:2], data[j][:2]
        left, right = truth[i], truth[j]
        if (decision(w, p), decision(w, q)) != (left, right):
            continue
        total += 1
        for k, (one, two) in enumerate(
            (((q[0], p[1]), (p[0], q[1])), ((p[0], q[1]), (q[0], p[1])), (q, p))
        ):
            matches[k] += int((decision(w, one), decision(w, two)) == (right, left))
    if matches[2] != total:
        raise ValueError("Failed joint intervention")
    return total, *matches


def audit():
    if not probe.READY.exists():
        return []
    points = probe.checked()
    w = e.MATRIX.unpack(e.path(e.VOTE).read_bytes()[-e.MATRIX.size :])
    doc = d.checked()
    examples = span.reference.exam()
    rows, pairs = [], []
    for k, domain in enumerate(("Quakes", "Rain")):
        sl = slice(k * d.EXAM, (k + 1) * d.EXAM)
        block = points[sl]
        info = doc["data"][d.N :][sl]
        target = []
        for (seq, y), q in zip(info, examples[sl], strict=True):
            # Only the wording of the record annotation differs. No string
            # matching or target information enters the model at inference.
            target.append(
                e.supervision(
                    seq,
                    y,
                    {**q, "user": q["user"].replace(" station.", " exhibit.")},
                    doc["names"][q["index"]],
                )
            )
        goal = [g[2] for g in target]
        counts = [0] * 9
        for rec, expected in zip(block, target, strict=True):
            a, b, month, obs, slot, gate, token = rec
            m, n, y = expected
            actual = label(token)
            flags = [
                (y != 0 and month == m),
                (y == 0 and month == m),
                (y == 2 and obs == n),
                (y != 2 and obs == n),
                decision(w, (a, b)) == y,
                gate and 0 <= slot <= 2,
                actual == y,
                y == 2 and actual in (0, 1),
                y != 2 and actual == 2,
            ]
            counts = [v + int(q) for v, q in zip(counts, flags, strict=True)]
        rows.append(row(domain, *counts))
        for a, b, case in PAIRS:
            pairs.append(row(domain, case, *patch(w, block, goal, a, b)))
    return [
        "Unseen names on 480 supplied histories per domain. The first four columns count exact location and missing evidence for the month (336 present, 144 missing) and the usable measurement (192 ready, 288 unavailable until more evidence arrives). Readout measures the isolated three-way choice. Active counts accepted opening slots. First requires the actual first token to select the right type of action, combining both verdicts. Needless counts searches after sufficient evidence. Premature counts verdicts with missing evidence.",
        "",
        *table(
            "Domain/Month/Missing/Measurement/Missing/Readout/Active/First/Needless/Premature",
            rows,
            1,
        ),
        "Counterfactual swaps inside the isolated action readout. Intact counts pairs with both actions correct before the swap, out of 48. Month and Measurement swap only that score in both directions. Both exchanges the full input to the readout and must reproduce the donor by construction. The last row for each domain should retain the same action when a measurement changes but the subject record is still absent. No answer or tool session is scored from a patched state.",
        "",
        *table("Domain/Pair/Intact/Month/Measurement/Both", pairs, 2),
    ]


def trials(engine=x, arms=e):
    if not engine.stage().marker(arms.RESET).exists():
        return []
    engine.checked(arms.RESET)
    qs = span.reference.exam()
    br = earlier.br
    short = t.b.confirm.questions()
    goal = br.scoring.score(
        short, t.b.confirm.study().teacher().checked(t.b.t.s.TEST)["rows"], t.b.t.KINDS
    )[1]
    base = t.checked(t.e.BASE)[0][-384:]
    old = br.score(short, br.decode(short, base), goal)[2]
    results, budget, paired = [], [], []
    hits = {}
    for arm in arms.ORDER[:-1]:
        items, sec, rss = engine.checked(arm)
        starts = [v[0] for v, _ in items[: probe.N]]
        if arm == arms.BASE:
            original = starts
        if arm == e.VOTE and [v[0] for v, _ in items[: probe.N]] != [
            q[-1] for q in probe.checked()
        ]:
            raise ValueError("First action changed outside probe")
        hits[arm] = span.success([(s, v[-1] == 2) for v, s in items[: probe.N]], qs)
        valid, _, keep = br.score(short, br.decode(short, items[-384:]), goal)
        changes = sum(i != j for i, j in zip(items[-384:], base, strict=True))
        n = x.prev.N + len(t.b.d.source.repeats(x.prev.N))
        cost = arms.path(arm).stat().st_size - arms.path(arms.BASE).stat().st_size
        budget.append(
            row(
                arm,
                1815547392 + cost // 4,
                870546524 + cost,
                sum(a != b for a, b in zip(original, starts, strict=True)),
                changes,
                valid,
                *(
                    v
                    for u in br.scoring.UNITS[:3]
                    for v in earlier.previous.old.change(keep[u], old[u])
                ),
                f"{1000 * sec / n:.2f}",
                f"{rss:.1f}",
            )
        )
    if span.reference.DEST.exists():
        hits["120B"] = span.success(
            [(text, done) for _, text, _, done in span.reference.checked()["rows"]], qs
        )
    for k, domain in enumerate(("Quakes", "Rain")):
        start = k * d.EXAM
        key = set(range(start, start + d.EXAM))
        for arm, win in hits.items():
            results.append(
                row(
                    domain,
                    arm,
                    *span.counts(
                        {j - start for j in win & key}, qs[start : start + d.EXAM]
                    ),
                )
            )
            if "120B" in hits and arm != "120B":
                teacher = hits["120B"] & key
                now = win & teacher
                base = hits[e.BASE] & teacher
                paired.append(
                    row(
                        domain,
                        arm,
                        len(teacher),
                        len(now),
                        len(teacher - now),
                        len(now - base),
                        len(base - now),
                    )
                )
    return [
        "All 1,344 Joint replies were reproduced before and after the edit. Each direct comparison allows 24 tokens. All requires the entire reply and termination. Four requires both measurement changes in both instruction directions. The same 12 subjects occur in both domains.",
        "",
        *table("Domain/Head/All/FACT/One/Two/Three/WEB/Decide/Four", results, 2),
        *(
            [
                "Retained teacher successes. Gained and Lost compare with Joint.",
                "",
                *table("Domain/Head/Teacher/Kept/Missed/Gained/Lost", paired, 2),
            ]
            if paired
            else []
        ),
        "Total file size excludes runner code. Opening counts changed first tokens on the 960 command histories against Joint. Changed covers the 384 earlier reasoning prompts compared with the disabled command head. Gains and losses cover teacher successes. Elapsed time per request and peak process RSS in MiB include repeated prompts.",
        "",
        *table(
            "Head/Parameters/Bytes/Opening/Changed/Valid/Answers/Gained/Lost/Reversals/Gained/Lost/Four/Gained/Lost/ms per request/RSS",
            budget,
            1,
        ),
    ]


def report():
    if not e.READY.exists():
        return []
    a, b, c, f, g = e.checked()["training"]
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#do-evidence-scores-tell-the-model-when-it-can-answer). Joint is the existing longer argument model. Locate retrains two context projections. Evidence also uses their scores to select the action. Compact replaces three action rows with their sum. Reverse flips both score contributions with the intercept fixed.",
        "",
        f"Development only. Month localization succeeded on {a} of 168 supplied records and the missing month was detected on {b} of 72. Measurement localization succeeded on {c} of 96 supported decisions and the model detected insufficient evidence on {f} of 144. The classifier chose {g} of 240 actions. Compact removes {e.SAVING // 4:,} parameters and {e.SAVING:,} bytes relative to Joint before runner code.",
        "",
        *audit(),
        *earlier.actions.evidence_rows(
            "the evidence margins", space_audit.sessions("presence"), e.ORDER
        ),
        *trials(),
        *earlier.actions.evidence_rows(
            "one transplanted projection at a time", space_audit.sessions(), split.ORDER
        ),
        *trials(split, split),
    ]
