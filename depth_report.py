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
from relay_study import MODES, check, panel, path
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


def stop_summary(rows):
    """Hold the start and all tables fixed across the four different requests."""
    cases = {}
    for q, r in zip(panel(FINAL), rows, strict=True):
        i, step, j = map(int, q.uid.split("-")[-3:])
        if r["uid"] != q.uid or (not r["done"] and r["answer"]):
            raise ValueError("Invalid answer for depth comparison")
        cases.setdefault((i, j), {})[step] = q, r["answer"]
    _, count, stages = STUDY[FINAL]
    if set(cases) != {(i, j) for i in range(count) for j in range(3)}:
        raise ValueError("Incomplete stopping comparison")
    exact = trained = complete = fifth = both = at_six = overshot = same = sixth = 0
    for group in cases.values():
        if (
            set(group) != set(stages)
            or len(
                {
                    q.prompt.replace(f"after step {step}?", "after step ?")
                    for step, (q, _) in group.items()
                }
            )
            != 1
        ):
            raise ValueError("Mismatched table, wording or starting letter")
        correct = {step for step, (q, a) in group.items() if a == q.gold}
        exact += len(correct)
        trained += {2, 4, 6} <= correct
        complete += len(correct) == len(stages)
        fifth += 5 in correct
        both += {5, 6} <= correct
        _, a = group[5]
        q, b = group[6]
        at_six += a in set(q.options)
        overshot += a == q.gold
        same += a == b and a in set(q.options)
        sixth += b == q.gold
    return exact, trained, complete, fifth, at_six, overshot, same, sixth, both


def results():
    from closing_positions import results as positions
    from closing_report import results as closing
    from context_fit import results as fitted_context
    from interchange_report import results as interchange_results
    from order_report import results as order_results
    from pair_report import results as pair_results
    from parent_report import results as fullwidth
    from rollback_report import report as rollback
    from route_letters import report as letters
    from route_memory_report import compare as compare_answers
    from route_memory_report import report as memory
    from route_projection import report
    from route_protect_report import results as protected
    from route_restore_report import results as restored
    from route_wording_report import results as wording
    from suffix_report import report as suffix
    from threshold_shift import results as threshold_results
    from trace_deploy import results as trace_deployment

    out = [
        "### Does the teacher transfer to a new stopping point?",
        "",
        "We withhold 24 new table sets and change the wording. Each row measures 72 questions. All requires three correct replies for a set. Other start counts answers at the requested step on the wrong route. Early and Late require the right route. Both counts an error on both route and step. Only steps two, four and six appear in the teacher prompts used for training. Both fits labeled even and odd stops also practice step five. The remaining fits with these teacher prompts omit it. Losses count complete sets solved by the direct or deliberating 120B teacher and missed by a student on the same questions.",
        "",
        "The two [relabeling conditions](ACTIVATIONS.md#can-we-change-the-requested-stop-and-keep-the-teacher-answer) each replace one of three copies of the examples with a matched version. Both relabel intermediate letters and shuffle entries. Even and odd stops moves the starting point forward one step, subtracts one from the request and appends an irrelevant table. Even stops, relabeled keeps the original step counts. Both retain the same teacher labels. These follow-ups use a development panel that informed the design.",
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
        matched_keys = sum(
            x["gold"] == y["gold"]
            for x, y in zip(labels["mapped"], labels["key"], strict=True)
        )
        out += [
            f"On {shared} of 288 training prompts, both teacher modes produced individual capital letters. They differed {differences} times. The deliberating teacher matched the answer key {matched_keys} times. The two teacher fits keep their respective mistakes. Key supervision replaces only the target.",
            "",
        ]
        if matched_keys == shared:
            out += [
                "The deliberating teacher and the key provided identical training labels. These final letters alone cannot tell us whether a student learned the teacher’s procedure. The key run at the same layers tests repeatability.",
                "",
            ]
    teacher = {}
    measurements = []
    controls = []
    retention = []
    changes = []
    stops = []
    for mode in MODES:
        f = path("teacher", FINAL, mode)
        if not f.is_file():
            continue
        answers = check(read(f), path_for("teacher").name, FINAL, mode)
        teacher[mode] = depth_scores(answers, FINAL)
        stops.append(row("120B", mode, *stop_summary(answers)))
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
                stops.append(row(f"{title} · {seed}", mode, *stop_summary(answers)))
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
            (a, m, b, m)
            for a, b in (
                ("weak", "base"),
                ("weak", "weakquick"),
                ("weakshift", "weakpermuted"),
                ("weakshift", "weak"),
                ("weakshift", "shift"),
                ("weakpermuted", "permuted"),
                ("weakquick", "quick"),
            )
            for m in LAYOUTS
        )
        compare.extend(
            ("shift", m, ref, m)
            for ref in ("permuted", "mapped", "base")
            for m in LAYOUTS
        )
        compare.extend(
            ("linked", m, other, m)
            for other in ("mapped", "rotated", "endpoint", "base")
            for m in LAYOUTS
        )
        for x, a, y, b in compare:
            if (x, a) in data and (y, b) in data:
                for stage in data[x, a]:
                    first, second = data[x, a][stage], data[y, b][stage]
                    stats = compare_answers(first, second)
                    changes.append(
                        row(
                            seed,
                            f"{names[x]} · {a}",
                            f"{names[y]} · {b}",
                            stage,
                            *stats[:2],
                            *stats[-2:],
                            *paired(second[1], first[1]),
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
            "Compare X against Y at each stopping point. The first block counts individual answers and the second counts sets of three correct answers. Each 95% interval uses 2,000 whole-set resamples. These are exploratory comparisons across several depths and edits.",
            "",
            "| Seed | X | Y | Steps | Gained | Lost | Net pp | 95% interval | Sets gained | Sets lost | Set pp | 95% interval |",
            "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|",
            *changes,
            "",
        ]
    if stops:
        out += [
            "### Does the student skip step five?",
            "",
            "Keep the same starting letter and tables across four separate requests. Total counts correct answers out of 288. Each later column counts routes out of 72. Even stops requires two, four and six correct on the same route. All four adds step five. Only the two mixed-depth fits practice step five. Both requires steps five and six correct on their respective prompts.",
            "",
            "Among replies to the five-step request, At six counts letters at the sixth step on any route. Overshot counts the correct sixth letter for this start. Same sixth counts any sixth-step letter repeated on the six-step request. These are errors on step five. Right at six scores the actual six-step request. This diagnostic was added after inspecting the first edited model. It cannot identify how a letter was computed.",
            "",
            "| Model | Mode | Total | Even stops | All four | Right at five | At six | Overshot | Same sixth | Right at six | Both |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *stops,
            "",
        ]
    if controls:
        out += start_table(controls, heldout=True)
    return (
        out
        + rollback()
        + suffix()
        + protected()
        + restored()
        + closing()
        + positions()
        + fitted_context()
        + fullwidth()
        + wording()
        + letters()
        + report()
        + memory()
        + interchange_results()
        + order_results()
        + threshold_results()
        + pair_results()
        + trace_deployment()
    )
