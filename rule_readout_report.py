"""Compare unseen participant predictions with internal ranks and complete native answers."""

import rule_family_stats as groups
import rule_people_trial as test
import rule_readout as probe
from followups import row
from width_study import read

r = probe.r


@r.trial.mix.source_snapshot()
def report():
    if not probe.DONE.exists():
        return []
    data = probe.checked()
    membership, ranks, changes = [], [], []
    for panel, train in probe.FOLDS.items():
        teacher = set(read(r.marker(panel))["config"]["teacher"])
        for stage in probe.STAGES:
            record = data[panel][stage]
            membership.append(
                row(panel, " and ".join(train), stage, *record["mentions"])
            )
            for k in probe.HEADS:
                scores = record["outcomes"][k]
                ranks.append(
                    row(
                        panel,
                        stage,
                        k,
                        *(scores[v][1] for v in probe.POOLS),
                        scores["predicted"][0],
                        scores["predicted"][2],
                        scores["predicted"][3],
                    )
                )
        if not test.marker(panel).exists():
            continue
        observed = test.checked(panel)["results"]
        families = groups.families(r.PANELS[panel])
        base = probe.trace.PAIRS(observed["after"]["scores"])
        for k in test.ARMS[1:]:
            arm = observed[k]
            hits = probe.trace.PAIRS(arm["scores"])
            gained, lost, better, worse, ties, p = groups.grouped(
                families, base & teacher, hits & teacher
            )
            changes.append(
                row(
                    panel,
                    k,
                    arm["scores"].count("correct"),
                    len(hits),
                    len(hits - base),
                    len(base - hits),
                    len(hits & teacher),
                    len(teacher - hits),
                    gained,
                    lost,
                    better,
                    worse,
                    ties,
                    f"{p:.4f}",
                )
            )
    lines = [
        "### Which people can the model identify in its final layer?",
        "",
        "Three [linear probes](ACTIVATIONS.md#which-candidates-compete-in-the-last-block) use separate training groups and the original Project activations. Empty closes the work field immediately. After uses the model’s calculation. Mentions counts how many of the four people in each prompt are among the four highest membership scores. Exact requires all four, regardless of order. A person’s presence does not indicate the correct answer.",
        "",
        "| Panel | Fit on | Stage | Mentions /576 | Exact /144 |",
        "|---|---|---|---:|---:|",
        *membership,
        "",
        "Products subtracts the second gate-times-clue contribution from the first for each name, applying SiLU to the gates. Roles fits a signed clue role for each person and multiplies it by the sign of the original rule gate. Direct predicts the answer name in a single linear step.",
        "",
        "The first four scores require both questions in a pair to rank the correct person first. Two uses the two correct answers and is an oracle diagnostic. Four uses everyone named in the question. Twelve uses the whole name list. Predicted uses only the four people selected by the membership probe. The last three columns give individual hits, teacher successes and pairs also solved by unrestricted generation for Predicted. These are internal rankings, with no credit for model performance.",
        "",
        "| Panel | Stage | Readout | Two /72 | Four /72 | Twelve /72 | Predicted /72 | Hits /144 | Teacher overlap | Generated overlap |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *ranks,
        "",
    ]
    if changes:
        lines += [
            "### Does selecting participants change generated answers?",
            "",
            "The [selection test](ACTIVATIONS.md#can-a-decoded-set-of-people-guide-a-causal-intervention) uses the same work cache for each answer. Keep zeros the sixteen up channels for the eight unselected names. Boost doubles the eight channels for the selected names. Shift rotates each selection by one name. Prompt keeps the four people in the question. Double and Mute affect all 24 channels. Only the initial answer token is affected directly. All baseline activations matched byte for byte. Self replacement and rollback restored the original answer tokens.",
            "",
            "Changes compare with After on each panel. Better, Worse, Tied and the exact grouped p-value compare teacher successes retained in each of the twelve groups. These exploratory comparisons have no correction for multiple testing. All interventions are diagnostic.",
            "",
            "| Panel | Edit | Answers /144 | Pairs /72 | Gained | Lost | Teacher kept | Missed | Teacher gains | Teacher losses | Better | Worse | Tied | Grouped p |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *changes,
            "",
        ]
    return lines
