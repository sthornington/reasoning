"""Paired route, tool and reasoning outcomes for the original-width text checkpoints."""

from statistics import mean

from condition_report import interval
from followups import row, wins
from infer import path_for
from parent_deploy import FMT, cfg, parent, pr, study, tag, trial
from reasoning_guard import ROOT, expected_id, validate
from relay_study import check, panel, path
from route_restore_report import mcp
from skills_probe import digest
from width_study import read


def paired(data, fp, mode):
    _, pairs, _ = validate(data, fp, mode)
    return sum(pairs.values()), sum(g["correct"] for g in data["games"])


def paired_routes(after, reference):
    groups = [set() for _ in range(24)]
    for q in panel(parent.FINAL):
        groups[int(q.uid.split("-")[-3])].add(q.uid)
    if any(len(g) != 12 for g in groups) or not (after | reference) <= set.union(
        *groups
    ):
        raise ValueError("Unmatched route families")
    diffs = [100 * (len(after & g) - len(reference & g)) / 12 for g in groups]
    return (
        len(after & reference),
        len(reference - after),
        len(after - reference),
        f"{mean(diffs):+.2f}",
        interval(diffs),
    )


def stopping(wins):
    hits = {k: set() for k in (2, 4, 5, 6)}
    for uid in wins:
        family, stop, start = map(int, uid.split("-")[-3:])
        hits[stop].add((family, start))
    return [
        *(len(group) for group in hits.values()),
        len(set.intersection(*hits.values())),
    ]


def results():
    if not any(parent.done(a).exists() for a in parent.ARMS):
        return []
    rows = []
    references = {}
    wins_by_arm = {}
    teacher = trial.count_routes(
        check(
            read(path("teacher", parent.FINAL, "deliberating")),
            path_for("teacher").name,
            parent.FINAL,
            "deliberating",
        )
    )
    for arm, title in parent.ARMS.items():
        if not parent.done(arm).is_file():
            continue
        name = parent.name(arm)
        meta = parent.verify(arm)
        norm = sum(x * x for x in meta["norms"].values()) ** 0.5
        fp = meta["model"]
        native = check(
            read(path(name, parent.FINAL, "direct")), fp, parent.FINAL, "direct"
        )
        if read(parent.done(arm)) != {
            "model": fp,
            "spec": digest(meta),
            "answers": digest(native),
        }:
            raise ValueError("Wrong parent result")
        for fmt in ("Native", FMT):
            direct = long = ("–", "–")
            compact = "–"
            if fmt == "Native":
                route = trial.count_routes(native)
                tools = mcp(name, fp)
                n = "student" if arm == "plain" else name
                if (ROOT / n / "complete.json").is_file():
                    direct, long = (
                        paired(read(ROOT / n / (m + ".json")), expected_id(n), m)
                        for m in pr.MODES
                    )
                storage = read(parent.LAB / name / "export.json")["bytes"]
            else:
                key = tag(arm)
                if not study.done(key).is_file():
                    continue
                config = cfg(arm)
                data = trial.replay_data(key, config, name, fmt)
                log = read(study.done(key))
                if log["spec"] != config or digest(data) != log["digest"]:
                    raise ValueError("Incorrect parent export replay")
                research, routes, answers = data
                route = trial.count_routes(routes)
                tools = wins(research[study.STANDARD]["independent"]["rows"])
                compact = len(wins(research["Compact-example"]["independent"]["rows"]))
                direct = paired(answers, config["model"], "direct")
                if (
                    pr.destination(name, fmt, False) / "deliberating-complete.json"
                ).is_file():
                    long = paired(
                        pr.checked(name, fmt, "deliberating")[0],
                        config["model"],
                        "deliberating",
                    )
                storage = config["weights"]["bytes"]
            if arm == "plain":
                references[fmt] = route
            wins_by_arm[fmt, arm] = route
            prior = references.get(fmt)
            rows.append(
                row(
                    title,
                    fmt,
                    f"{storage / 1e9:.3f}",
                    f"{norm:.4f}",
                    len(route),
                    len(teacher - route),
                    len(prior - route) if prior is not None and arm != "plain" else "–",
                    len(route - prior) if prior is not None and arm != "plain" else "–",
                    len(tools) if tools is not None else "–",
                    compact,
                    *direct,
                    *long,
                )
            )
    comparisons = [
        row(
            fmt,
            parent.ARMS[ref],
            *paired_routes(wins_by_arm[fmt, "transfer"], wins_by_arm[fmt, ref]),
        )
        for fmt in ("Native", FMT)
        for ref in ("plain", "rotate")
        if (fmt, "transfer") in wins_by_arm and (fmt, ref) in wins_by_arm
    ]
    return [
        "### Can the learned update travel back to the unpruned model?",
        "",
        "Add the change in 12 query and value matrices to the original 3.43B text backbone. The [control](ACTIVATIONS.md#does-the-learned-route-update-work-before-pruning) moves each change by one attention head. Norm measures the change after BF16 rounding, before any further quantization. File size covers native tensor storage or the standalone GGUF. All three keep the same text parameter count.",
        "",
        "Missed counts the deliberating teacher’s route successes lost by the one-pass student. Lost and Gained compare with the unedited model in the same format. Tools and Short count direct independent decisions out of 24 with the original and shorter instructions, both with the example. Pairs and Games use the direct protocol. Long repeats those tasks in deliberation mode. The native original reasoning scores come from the matching vendor text backbone. A dash indicates no verified comparison.",
        "",
        "| Model | Format | GB | Norm | Routes /288 | Missed | Lost | Gained | Tools | Short | Pairs /112 | Games /24 | Long pairs | Long games |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "For each of 72 starting points ask for four different stops. All four requires the same start to succeed at every stop. The teacher solved all 72 groups. The fifth step was absent from training.",
        "",
        "| Model | Format | Two | Four | Five | Six | All four |",
        "|---|---|---:|---:|---:|---:|---:|",
        *(
            row(parent.ARMS[arm], fmt, *stopping(correct))
            for (fmt, arm), correct in wins_by_arm.items()
        ),
        "",
        *(
            [
                "Compare the trained change with each reference on the same cases. Net is the difference in percentage points. Exploratory 95% intervals resample the 24 table sets 2,000 times, keeping all starts and stops together. These estimates describe one training seed on a panel used in development.",
                "",
                "| Format | Reference | Shared | Lost | Gained | Net | 95% interval |",
                "|---|---|---:|---:|---:|---:|---|",
                *comparisons,
                "",
            ]
            if comparisons
            else []
        ),
    ]
