"""Use a deliberating reference on the exact direct-mode questions."""

import random

import dense_three_contrast_reason as task
import dense_three_contrast_report as study
from dense_channel_report import table
from followups import row

TITLE = "**How many of the deliberating teacher’s decisions survive?**"
ANCHOR = "how-many-of-the-deliberating-teachers-decisions-survive"
m = study.m
f = study.f


def milestones():
    yield task.DEST
    for c in study.fit.CUTS:
        yield m.trial.marker(c)


def interval(qs, mask, before, after):
    if not mask or not (before | after) <= mask:
        raise ValueError("Missing or misaligned units")
    sizes = [0] * 24
    delta = [0] * 24
    for i in mask:
        unit = qs[i]["unit"]
        if qs[i]["topic"] != unit % 2 or not 0 <= unit < 24:
            raise ValueError("Wrong topic")
        sizes[unit] += 1
        delta[unit] += int(i in after) - int(i in before)
    if len(set(sizes)) != 1:
        raise ValueError("Unbalanced subjects")
    rng = random.Random(381013)
    changes = sorted(
        sum(delta[2 * rng.randrange(12) + j % 2] for j in range(24))
        for _ in range(1000)
    )
    return (sum(delta), changes[24], changes[974])


def paired(qs, mask, base, hits, teacher):
    starts = set(mask)
    if any(i % 4 or (i ^ 16) not in starts for i in starts):
        raise ValueError("Unpaired order")
    prompts = {i + k for i in starts for k in range(4)}
    pairs = {i for i in starts if i % 32 < 16}

    def units(s):
        groups = study.score.groups(s) & starts
        return (
            s & prompts,
            groups,
            {i for i in pairs if i in groups and i + 16 in groups},
        )

    for name, part, b, a, t in zip(
        ("Replies", "Groups", "Both orders"),
        (prompts, starts, pairs),
        units(base),
        units(hits),
        units(teacher),
        strict=True,
    ):
        yield (
            name,
            len(part),
            *study.retention(b, a, t),
            *interval(qs, part, b & t, a & t),
        )


def recovery(qs, mask, direct, target, base, hits):
    if not mask or not (direct | target | base | hits) <= set(range(len(qs))):
        raise ValueError("Unmatched replies")
    for label, part in (
        ("Shared", direct & target),
        ("Recovered", target - direct),
        ("Lost", direct - target),
    ):
        ref = part & mask
        if ref:
            before = base & ref
            after = hits & ref
            yield (
                label,
                len(ref),
                len(after),
                len(ref - after),
                len(after - before),
                len(before - after),
                *interval(qs, mask, before, after),
            )


def report():
    if not task.DEST.exists():
        return []
    qs = m.data.exam()
    novel = study.novel(qs)
    familiar = set(range(0, len(qs), 4)) - novel
    records, seconds = task.checked()
    target = study.score.hits(qs, [(t, d) for _, t, _, d, _ in records])[1]
    direct = study.score.hits(
        qs, [(t, d) for _, t, _, d in task.direct.checked(False)]
    )[1]
    scores = [
        ("120B", "direct", direct, direct),
        ("120B", "deliberating", direct, target),
    ]
    comparisons = []
    for c in study.fit.CUTS:
        if not m.trial.marker(c).exists():
            continue
        raw = m.verify(c)
        exact = {
            a: study.score.hits(qs, [(text, ids[-1] == 2) for ids, text in raw[a]])[1]
            for a in f.ORDER[:-1]
        }
        for a, hits in exact.items():
            scores.append((c, a, exact[f.BASE], hits))
        for a in (study.fit.INTENT, study.fit.DIRECT):
            for b in (study.fit.LABELS, study.fit.SWAP):
                for name, mask in (("Unfamiliar", novel), ("Familiar", familiar)):
                    old, now = (study.score.groups(exact[k]) & mask for k in (b, a))
                    comparisons.append(
                        row(
                            c,
                            name,
                            a,
                            b,
                            len(now - old),
                            len(old - now),
                            *interval(qs, mask, old, now),
                        )
                    )
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "On the same 768 questions the teacher can now use 768 tokens, including the final reply. Students and the original teacher use direct answers limited to 24 tokens. All receive the same evidence. Timing covers generation and any forced continuations. Early and Limit count requests that required closing the thinking segment. Unfinished counts final replies that did not stop.",
        "",
        *table(
            "Closed/Limit/Early/Unfinished/Mean tokens/Seconds",
            [
                row(
                    *(sum(r[4] == key for r in records) for key in task.clock.STATES),
                    sum(not r[3] for r in records),
                    f"{sum(r[2] for r in records) / len(records):.1f}",
                    f"{seconds:.1f}",
                )
            ],
            0,
        ),
    ]
    for name, mask in (("Unfamiliar", novel), ("Familiar", familiar)):
        subset = {i + k for i in mask for k in range(4)}
        rows = []
        for c, a, base, hits in scores:
            rows.extend(row(c, a, *v) for v in paired(qs, mask, base, hits, target))
        out.extend(
            [
                f"**{name} wording.** Deliberation gained {len((target - direct) & subset)} replies and lost {len((direct - target) & subset)} relative to the direct teacher. Teacher, Kept and Missed use the deliberating reference. Groups require all four replies. Both orders requires eight. Gained, Lost and Net compare retained successes with the direct teacher for the teacher rows and Operator for the student rows. Low and High are 95% bootstrap limits for Net across 1,000 resamples of the 24 subjects within topics. They describe only these wordings.",
                "",
                *table(
                    "File/Write/Unit/Total/Exact/Teacher/Kept/Missed/Gained/Lost/Net/Low/High",
                    rows,
                    3,
                ),
            ]
        )
    if comparisons:
        changes = []
        for region, subset in (
            ("All", set(range(len(qs)))),
            ("Unfamiliar", {i + k for i in novel for k in range(4)}),
            ("Familiar", {i + k for i in familiar for k in range(4)}),
        ):
            for c, a, base, hits in scores[2:]:
                changes.extend(
                    row(c, region, a, *v)
                    for v in recovery(qs, subset, direct, target, base, hits)
                )
        out.extend(
            [
                "Follow-up split of individual replies. Shared covers questions solved by both teacher modes. Recovered covers successes unique to the longer run. Lost covers successes unique to the short run. Gained and Dropped compare with Operator within each subset. Limits resample whole subjects with the same procedure as above. These subsets describe the observed teacher runs, not intrinsic task difficulty.",
                "",
                *table(
                    "File/Language/Write/Subset/Questions/Right/Missed/Gained/Dropped/Net/Low/High",
                    changes,
                    4,
                ),
                "Paired changes in complete groups against the answer key. Won and Dropped compare the named deployments on all groups, including those missed by the teacher. Low and High use the same subject resampling.",
                "",
                *table(
                    "File/Language/Write/Compared with/Won/Dropped/Net/Low/High",
                    comparisons,
                    4,
                ),
            ]
        )
    return out
