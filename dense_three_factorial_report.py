"""Require exact replies across topic, subject position and threshold changes."""

import dense_three_factorial_trial as trial
from dense_channel_report import table
from dense_three_topic_report import success
from followups import row

data = trial.data
fit = trial.fit
TITLE = "**Can the same stored edit handle a new measurement and a different question order?**"
ANCHOR = (
    "can-the-same-stored-edit-handle-a-new-measurement-and-a-different-question-order"
)
TEACHER = "120B"


def milestones():
    yield data.READY
    yield trial.marker(fit.RESET)
    yield trial.DEST


def cells(hits):
    return [
        {i for i in range(data.COUNT) if i + j * data.COUNT in hits} for j in range(4)
    ]


def complete(ids):
    return {k for k in range(data.COUNT) if k % 20 < 10 and k in ids and k + 10 in ids}


def overlaps(base, hits, ref):
    before, kept = base & ref, hits & ref
    return [len(kept), len(ref - kept), len(kept - before), len(before - kept)]


def tally(by_arm, qs):
    subsets = [
        {i for i, q in enumerate(qs[: data.COUNT]) if q["gold"].split()[0] in tags}
        for tags in ({"FACT"}, {"WEB"}, {"YES", "NO"})
    ]
    if list(map(len, subsets)) != [72, 72, 96]:
        raise ValueError("Changed search or decision counts")
    rows, changes, consistent, shared = [], [], [], []
    group = {arm: cells(hits) for arm, hits in by_arm.items()}
    all_four = {arm: set.intersection(*parts) for arm, parts in group.items()}
    for arm, parts in group.items():
        for j, (label, hits) in enumerate(zip(data.CONDITIONS, parts, strict=True)):
            rows.append(
                row(
                    arm,
                    label,
                    *(len(hits & g) for g in subsets),
                    len(hits),
                    len(complete(hits & subsets[2])),
                )
            )
            if TEACHER in group and arm != TEACHER:
                shared.append(
                    row(
                        arm,
                        label,
                        *overlaps(group[fit.DATE][j], hits, group[TEACHER][j]),
                    )
                )
        for label, a, b in (
            ("Subject first to last, quake", 0, 1),
            ("Subject first to last, light", 2, 3),
            ("Quake to light, first", 0, 2),
            ("Quake to light, last", 1, 3),
        ):
            changes.append(
                row(
                    arm,
                    label,
                    len(parts[a] & parts[b]),
                    len(parts[b] - parts[a]),
                    len(parts[a] - parts[b]),
                )
            )
        stable = all_four[arm]
        catalog, web, verdict = (len(complete(stable & g)) for g in subsets)
        consistent.append(
            row(arm, len(stable), catalog, web, verdict, catalog + web + verdict)
        )
        if TEACHER in group and arm != TEACHER:
            shared.append(
                row(
                    arm,
                    "All eight",
                    *overlaps(
                        complete(all_four[fit.DATE]),
                        complete(stable),
                        complete(all_four[TEACHER]),
                    ),
                )
            )
    return [
        "Exact replies after trimming outer whitespace. Reversal requires both verdicts and supporting numbers to be correct when only the threshold changes.",
        "",
        *table(
            "File/Presentation/Catalog of 72/Date of 72/Verdict of 96/Total of 240/Reversal of 48",
            rows,
            2,
        ),
        "Change one aspect of the question on the same 240 histories. Both requires a correct reply before and after. Gained and Lost count only one side correct.",
        "",
        *table("File/Change/Both/Gained/Lost", changes, 2),
        "Four requires one history correct under all presentations. Eight also requires its paired threshold. Catalog and Date must stay the same while the verdict must switch.",
        "",
        *table(
            "File/Four of 240/Catalog of 36/Date of 36/Verdict of 48/Eight of 120",
            consistent,
            1,
        ),
        *(
            [
                "Teacher successes. Gained and Lost compare to Date under the same presentation. All eight uses only sets the 120B solved in full.",
                "",
                *table("File/Presentation/Kept/Missed/Gained/Lost", shared, 2),
            ]
            if shared
            else []
        ),
    ]


def report():
    if not data.READY.is_file():
        return []
    lines = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Sealed after fitting. Twelve new names, ten evidence histories, two thresholds and four presentations give 960 prompts. Quake uses earthquake magnitudes and Light uses sensor intensities. First and last refer to the requested name in the question. All versions of each history have identical correct replies. The models receive the records and any specified prior actions. This measures the next reply only. Each new name supplies twenty related histories per presentation.",
        "",
    ]
    if not trial.marker(fit.RESET).is_file():
        return lines
    s = trial.stage()
    q = trial.questions()
    s.checked(fit.RESET, panel=trial.PANEL)
    by_arm = {}
    if trial.DEST.is_file():
        by_arm[TEACHER] = success(
            [(a, done) for _, a, _, done in trial.reference().checked()["rows"]], q
        )
    costs = []
    for arm in trial.ORDER[:-1]:
        records, sec, rss = s.checked(arm, panel=trial.PANEL)
        by_arm[arm] = success([(a, seq[-1] == 2) for seq, a in records], q)
        n = len(q) + len(trial.t.b.d.source.repeats(len(q)))
        costs.append(
            row(
                arm,
                *(f"{v:.2f}" for v in s.buffers(arm, trial.PANEL)),
                f"{rss:.1f}",
                f"{sec * 1000 / n:.2f}",
            )
        )
    return [
        *lines,
        "Joint is the 1.82B reference. Matched is the original 1.54B compact model. Date refits the date pointer. Phase, Align, Combined and Opposite share that pointer. Restoring Matched reproduced all 960 responses.",
        "",
        *tally(by_arm, q),
        "Reported buffers and host RSS in MiB. Milliseconds per request include independent repeats. Output lengths can differ.",
        "",
        *table("File/KV/Device/All buffers/RSS/ms", costs, 1),
    ]
