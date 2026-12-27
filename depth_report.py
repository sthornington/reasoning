"""Preservation of the teacher's completed routes in both execution plans."""

from statistics import mean

from condition_report import interval
from depth_fit import (
    ARMS,
    FINAL,
    FIT,
    LAYOUTS,
    marker,
    sample_name,
    supervision,
    verify,
)
from followups import row
from infer import path_for
from relay_depth import STUDY
from relay_report import depth_scores, start_row, start_table
from relay_study import MODES, check, path
from width_study import SEEDS, read


def paired(before, after):
    _, count, _ = STUDY[FINAL]
    if not (before | after) <= set(range(count)):
        raise ValueError("Different six-table families")
    diff = [100 * ((i in after) - (i in before)) for i in range(count)]
    return (
        len(after - before),
        len(before - after),
        f"{mean(diff):+.2f}",
        interval(diff),
    )


def results():
    from route_letters import report as letters
    from route_memory_report import compare as compare_answers
    from route_memory_report import report as memory
    from route_projection import report
    from route_wording_report import results as wording

    out = [
        "### Does the teacher transfer to a new stopping point?",
        "",
        "We withhold 24 new table sets and change the wording. Each row measures 72 questions. All requires three correct replies for a set. Other start counts answers at the requested step on the wrong route. Early and Late require the right route. Both counts an error on both route and step. Only steps two, four and six appear in the training examples. Step five tests a new request. Losses count complete sets solved by the direct or deliberating 120B teacher and missed by a student on the same questions.",
        "",
        "The 2.45B fits update the query and value projections at six consecutive layers. Every ordinary run uses 26 visits. Repeat uses 32, sharing the same parameters and scaling the extra residual updates by one quarter. The repeated training variant uses those extra visits during fitting. All saved models run both ways. Reasoning and public tool checks on these exports use the ordinary one-pass setting.",
        "",
        "Three additional fits keep the same final answers. At the second and fourth layers of the selected window, we ask the frozen output projection to predict a letter on longer problems. Compare the teacher’s earlier answers for the same start, earlier answers for the next start and an extra copy of the final answer. We remove the two readouts before generation. [Intervention details](ACTIVATIONS.md).",
        "",
    ]
    if all(path("teacher", FIT, m).is_file() for m in MODES):
        labels = supervision()
        shared = len(labels["key"])
        differences = sum(
            x["gold"] != y["gold"]
            for x, y in zip(labels["mapped"], labels["quick"], strict=True)
        )
        out += [
            f"On {shared} of 288 training prompts, both teacher modes produced individual capital letters. They differed {differences} times. All fits use those same prompts and keep the teacher’s mistakes. Key supervision replaces only the target.",
            "",
        ]
    teacher = {}
    measurements = []
    controls = []
    retention = []
    changes = []
    for mode in MODES:
        f = path("teacher", FINAL, mode)
        if not f.is_file():
            continue
        answers = check(read(f), path_for("teacher").name, FINAL, mode)
        teacher[mode] = depth_scores(answers, FINAL)
        for stage, (hits, groups, *errors) in teacher[mode].items():
            controls.append(
                row("New", "120B", mode, stage, *start_row(answers, FINAL, stage))
            )
            measurements.append(
                row("120B", mode, stage, len(hits), len(groups), *errors, "–", "–")
            )
    for seed in SEEDS:
        data = {}
        names = {"base": "Starting model", **ARMS}
        for arm, title in names.items():
            file = marker(seed, arm)
            if not file.is_file():
                continue
            meta = verify(seed, arm)
            if read(file) != meta:
                raise ValueError("Inconsistent teacher fit identity")
            for mode in LAYOUTS:
                f = path(sample_name(seed, arm, mode), FINAL, "direct")
                answers = check(read(f), meta["model"], FINAL, "direct")
                active = depth_scores(answers, FINAL)
                data[arm, mode] = active
                for stage, (hits, groups, *errors) in active.items():
                    if mode == "plain":
                        for setting, reference in teacher.items():
                            shared = len(hits & reference[stage][0])
                            retention.append(
                                row(
                                    seed,
                                    title,
                                    setting,
                                    stage,
                                    shared,
                                    *compare_answers(active[stage], reference[stage]),
                                )
                            )
                    controls.append(
                        row(
                            "New",
                            f"{title} · {seed}",
                            mode,
                            stage,
                            *start_row(answers, FINAL, stage),
                        )
                    )
                    lost = [
                        len(teacher[m][stage][1] - groups) if m in teacher else "–"
                        for m in MODES
                    ]
                    measurements.append(
                        row(
                            f"{title} · {seed}",
                            mode,
                            stage,
                            len(hits),
                            len(groups),
                            *errors,
                            *lost,
                        )
                    )
        compare = [(a, "repeat", a, "plain") for a in names]
        compare.extend(
            ("mapped", m, b, m)
            for b in ("base", "quick", "weak", "key")
            for m in LAYOUTS
        )
        compare.extend(("shared", m, "mapped", m) for m in LAYOUTS)
        compare.extend(
            ("linked", m, other, m)
            for other in ("mapped", "rotated", "endpoint", "base")
            for m in LAYOUTS
        )
        for x, a, y, b in compare:
            if (x, a) in data and (y, b) in data:
                for stage in data[x, a]:
                    stats = paired(data[y, b][stage][1], data[x, a][stage][1])
                    changes.append(
                        row(
                            seed,
                            f"{names[x]} · {a}",
                            f"{names[y]} · {b}",
                            stage,
                            *stats,
                        )
                    )
    if measurements:
        out += [
            "| Fit | Mode | Steps | Right | All /24 | Other start | Early | Late | Both | Outside | Cut | Lost, direct | Lost, deliberating |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *measurements,
            "",
        ]
    else:
        out += ["Measurements are pending.", ""]
    if retention:
        out += [
            "### Which teacher successes does the one-pass student retain?",
            "",
            "Use the same 72 questions at each depth. Shared counts answers both got right. Gained and Lost count student-only and teacher-only successes. Sets require all three starts. The difference in individual accuracy uses the student minus the teacher, with 95% intervals from 2,000 whole-set resamples. The student gets 24 tokens. Direct and deliberating teachers get 24 and 768 respectively.",
            "",
            "| Seed | Student | Teacher | Steps | Shared | Gained | Lost | Sets gained | Sets lost | Net pp | 95% interval |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
            *retention,
            "",
        ]
    if changes:
        out += [
            "The paired change counts complete sets gained or lost by X against Y, with 95% intervals from 2,000 whole-set resamples.",
            "",
            "| Seed | X | Y | Steps | Gained | Lost | Net pp | 95% interval |",
            "|---|---|---|---:|---:|---:|---:|---|",
            *changes,
            "",
        ]
    if controls:
        out += start_table(controls, heldout=True)
    return out + wording() + letters() + report() + memory()
