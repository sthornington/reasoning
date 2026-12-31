"""Physical single-channel interventions scored on decisions rather than continuations."""

import dense_copy_report as audit
import dense_gate_decision as d
import dense_scalar
from followups import row

t = d.t


def interaction(counts):
    """Change from deleting row 0 with neighbors present versus absent."""
    with_others = counts["row"] - counts[d.BASE]
    alone = counts["whole"] - counts["rest"]
    return with_others, alone, alone - with_others


def panel(name, study=d):
    ready = [a for a in study.CASES if study.marker(a, name).is_file()]
    if not ready:
        return []
    teachers = audit.teachers(name)
    rows, costs, losses, cross = [], [], [], []
    outcomes = {}
    limits = []
    for arm in ready:
        cfg, data, res = study.checked(arm, name)
        if name == t.BOUND:
            replies = data["trials"][t.FIRST]["rows"]
            if arm == study.BASE:
                intact = replies
            limits.append(
                row(
                    arm,
                    sum(a != b for a, b in zip(intact, replies, strict=True)),
                    sum(not done for _, _, done in replies),
                    len(res["boundary"]["grounded"]),
                )
            )
        results = outcomes[arm] = audit.scores(name, res)
        for key, (hits, groups) in results.items():
            x, y = outcomes[d.BASE][key]
            rows.append(
                row(
                    key,
                    arm,
                    len(hits),
                    len(hits - x),
                    len(x - hits),
                    len(groups),
                    len(groups - y),
                    len(y - groups),
                )
            )
            for cap, classes in teachers.items():
                correct, complete = classes[key]
                losses.append(
                    row(
                        key,
                        arm,
                        cap,
                        len(correct),
                        len(correct - hits),
                        len(complete),
                        len(complete - groups),
                    )
                )
        costs.extend(audit.ref.expense(d.WIDE, arm, cfg, data, name))
    if {d.BASE, "row", "rest", "whole"} <= outcomes.keys():
        for task in outcomes[d.BASE]:
            for i, label in enumerate(("Items", "Groups")):
                counts = {a: len(values[task][i]) for a, values in outcomes.items()}
                cross.append(row(task, label, *interaction(counts)))
    return [
        "A complete answer must pass the original scoring rule. Gains and losses compare with intact wide Dual. The model and adapter occupy their original bytes.",
        "",
        "| Task | Edit | Correct | Gained | Lost | Groups | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *(
            [
                "Changed counts differences from the intact responses including length. Limit counts unfinished responses at the 24-token cap. Two unfinished responses of equal length are indistinguishable in these records.",
                "",
                "| Edit | Changed /240 | Limit /240 | Cited /240 |",
                "|---|---:|---:|---:|",
                *limits,
                "",
            ]
            if limits
            else []
        ),
        *(
            [
                "The signed changes below measure the effect of removing row 0. Difference subtracts the change when the neighbors are present from the change when they are absent.",
                "",
                "| Task | Unit | Neighbors present | Neighbors absent | Difference |",
                "|---|---|---:|---:|---:|",
                *cross,
                "",
            ]
            if cross
            else []
        ),
        "Teacher losses count previously solved items and groups at the indicated token budget.",
        "",
        "| Task | Edit | Teacher cap | Teacher | Lost | Teacher groups | Groups lost |",
        "|---|---|---:|---:|---:|---:|---:|",
        *losses,
        "",
        "The runner holds three temporary 11,151,360-byte host arrays to verify the edit and the restoration. The native buffer counts below exclude these diagnostic copies.",
        "",
        *audit.ref.cost_table(costs),
    ]


def report():
    lines = panel(t.BOUND) + panel(t.TRANSFER)
    if not lines:
        return []
    rescue = panel(t.BOUND, dense_scalar) + panel(t.TRANSFER, dense_scalar)
    return [
        "**Does the channel matter on complete decisions?** [Change the same physical gate rows](ACTIVATIONS.md#does-the-single-channel-result-carry-over-to-complete-decisions) in device memory before generation. Read back the entire gate matrix before and after generation and on reversal. Intact and restore must replay all responses from the ordinary runner. Each condition requires an exact second pass in reverse order.",
        "",
        "Row, near and twin remove channel 0, 2 and 8352 respectively. Together removes 0 and 8352. Whole removes 0 through 255. Spare2 keeps channel 2 within that group. Rest keeps channel 0.",
        "",
        *lines,
        *(
            [
                "**Can a single number repair the start?** [Compute one activation](ACTIVATIONS.md#can-one-number-at-the-start-restore-the-missing-computation) twice from the isolated start marker at load time. Store the matching value from channel 8352 in four host bytes. Row removes gate 0. First and second put the value back only at the specified position with that gate removed. Live takes the twin from the current prompt at the first position. Twice uses twice the stored value at the first position. Erase keeps the gate and suppresses the first activation alone. Intact, row and restore must match the earlier full-response measurements.",
                "",
                *rescue,
            ]
            if rescue
            else []
        ),
    ]


def screen():
    from functools import partial
    from types import SimpleNamespace

    import dense_start_repeat as trial

    if not trial.scan.DONE.is_file():
        return []
    docs = trial.scan.checked()
    ranking = []
    for layer, v in enumerate(docs):
        ranking.append(
            row(
                layer,
                v["index"],
                v["winner"],
                v["raw"],
                v["ties"],
                *(f"{100 * v[j]:.5f}" for j in ("train", "check", "later")),
            )
        )
    result = [
        "**Does the first position have one dominant channel?** [Rank the individual squared outputs](ACTIVATIONS.md#is-the-first-position-channel-exceptional-across-layers) in 25 layers. Train selects a channel on 512 histories. Check and Later give that channel's share on the start marker and five later positions on 256 separate histories. The check winner is ranked independently. Raw selects using activation alone. Ties counts equal raw maxima. The first position always sees the same token, so agreement checks numerical stability.",
        "",
        "| Layer | Selected | Check winner | Raw | Ties | Train % | Check % | Later % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *ranking,
        "",
        "Layer 2 controls show why outgoing weights matter. Each percentage is a share of the sum of individual squared contributions. It omits interactions between channels.",
        "",
        "| Channel | Raw start % | Projected start % | Projected later % |",
        "|---|---:|---:|---:|",
        *(
            row(k, *(f"{100 * value:.6f}" for value in vals))
            for k, *vals in docs[2]["examples"]
        ),
        "",
    ]
    for i, (top, twin) in trial.TARGETS.items():
        study = SimpleNamespace(
            CASES=trial.rows(i),
            BASE=trial.BASE,
            marker=partial(trial.marker, i),
            checked=partial(trial.checked, i),
        )
        lines = panel(t.BOUND, study) + panel(t.TRANSFER, study)
        if lines:
            result.extend(
                [
                    f"**Layer {i}.** The [replication](ACTIVATIONS.md#does-ranking-the-projected-start-contribution-predict-which-row-to-spare) removes leader {top}, twin {twin}, nearby channel 2 or the whole group. Spare keeps only the leader in group 0. Spare2 keeps only channel 2.",
                    "",
                    *lines,
                ]
            )
    return result
