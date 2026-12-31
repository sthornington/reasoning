"""Check when learning the correct lookup starts transfers to finished decisions."""

import dense_copy_report as contrast
import dense_request_trial as trial
import evidence_choice as evidence
from followups import row

f, t, ref = trial.f, trial.t, contrast.ref


def fits(f=f, *, transitions=False):
    rows = []
    for k in f.FILES:
        if not f.marker(k).is_file():
            continue
        doc = f.checked(k)
        for rule, fit in doc["edits"].items():
            rows.append(
                row(
                    k,
                    rule,
                    *doc["before"],
                    *doc["wide"],
                    *doc["selected"],
                    *fit["approx"],
                    *(
                        f"{fit[q]:.6f}"
                        for q in (
                            "fit_error",
                            "guard",
                            "preservation",
                            "rounding_error",
                            "response",
                        )
                    ),
                )
            )
    if not rows:
        return []
    return [
        "**Does the next action change after a lookup?** [Train on returned evidence](ACTIVATIONS.md#can-a-returned-result-change-the-next-tool-choice) using the same two slots. Switch learns all required calls, Initial gives zero change targets after requests, Swap exchanges the labels for a lone returned card and a lone returned measurement. Rollback restores Joint. The 36 FACT and 36 WEB training positions include both original and returned histories. Selected counts eligible positions. Estimates use the original competitor scores."
        if transitions
        else "**Can we recover missing lookups?** [Train two spare directions](ACTIVATIONS.md#what-happens-if-we-protect-the-wrong-actions) on the tool actions the compact student missed and the uncut student got right. Request uses the required verbs, Fact always teaches FACT and Permute shuffles the verbs. Revert reopens Joint. These are training measurements. F and W count FACT and WEB first tokens, out of 72 and 12. Selected shows training counts. Estimate compares reconstructed scores to the unedited strongest rival and the other tool.",
        "",
        "Fit is the root mean square error on selected calls. Guard, Answer, Rounding and Teaching are maximum absolute changes. They measure the new write on protected prompts, drift of the fifteen answer readouts, rounding of the new tool directions and tool changes on the original 3,200 teaching positions. All use the original final normalization scale.",
        "",
        "| File | Rule | Old F | Old W | Wide F | Wide W | Selected F | Selected W | Estimate F | Estimate W | Fit | Guard | Answer | Rounding | Teaching |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def calls(catalog):
    data = catalog["runs"][t.e.STATIC][t.FIRST]["data"]
    facts = web = extra = 0
    for name, questions in (("first", t.e.g.t.task.panel()), ("second", t.e.g.panel())):
        for q, response in zip(questions, data[name]["rows"], strict=True):
            if response["uid"] != q["uid"]:
                raise ValueError("Different requests")
            kind, key, _ = response["actions"][0]
            needed = evidence.NEEDS[q["need"]]
            if not needed:
                extra += kind in ("web", "facts")
            elif kind == needed[0] and key == evidence.keys(q)[kind]:
                facts += kind == "facts"
                web += kind == "web"
    return facts, web, extra


def sequence(catalog):
    data = catalog["runs"][t.e.STATIC][t.FIRST]["data"]
    outcomes = [0] * 4
    total = 0
    for name, questions in (("first", t.e.g.t.task.panel()), ("second", t.e.g.panel())):
        for q, response in zip(questions, data[name]["rows"], strict=True):
            if q["uid"] != response["uid"]:
                raise ValueError("Unmatched search")
            if q["need"] != "both":
                continue
            total += 1
            first, *later = response["actions"]
            if tuple(first[:2]) != ("facts", q["name"]):
                continue
            kind, key = later[0][:2] if later else ("", "")
            if (kind, key) == ("web", q["month"]):
                i = 0
            elif kind == "facts":
                i = 1
            elif kind == "web":
                i = 2
            else:
                i = 3
            outcomes[i] += 1
    if total != 96:
        raise ValueError("Different two-tool panel")
    return sum(outcomes), *outcomes


def scores(panel, res):
    matched = contrast.scores(panel, res)
    if panel == t.BOUND:
        return {
            key: tuple({v for v in vs if v[0] >= 8} for vs in pair)
            for key, pair in matched.items()
        }
    return matched


def runs(panel, trial=trial):
    f = trial.f
    arms = {
        k: [a for a in f.ARMS if trial.marker(k, a, panel).is_file()] for k in f.FILES
    }
    if not any(arms.values()):
        return []
    rows, effects, pairs, mistakes, costs = [], [], [], [], []
    teachers = contrast.teachers(panel)
    for k, tests in arms.items():
        if not tests:
            continue
        for arm in (trial.joint, *tests):
            runner = trial.action if arm == trial.joint else trial
            cfg, data, res = runner.checked(k, arm, panel)
            current = scores(panel, res)
            if arm == trial.joint:
                old = current
            if panel == t.TRANSFER:
                effects.append(row(k, arm, *calls(data["catalog"])))
                pairs.append(row(k, arm, *sequence(data["catalog"])))
            costs.extend(ref.expense(k, arm, cfg, data, panel))
            for task, (items, groups) in current.items():
                before, complete = old[task]
                rows.append(
                    row(
                        k,
                        arm,
                        task,
                        len(items),
                        len(groups),
                        len(items - before),
                        len(before - items),
                        len(groups - complete),
                        len(complete - groups),
                    )
                )
                for cap, gold in teachers.items():
                    hits, blocks = gold[task]
                    if panel == t.BOUND:
                        hits, blocks = (
                            {v for v in vs if v[0] >= 8} for vs in (hits, blocks)
                        )
                    mistakes.append(
                        row(
                            k,
                            arm,
                            task,
                            cap,
                            len(hits),
                            len(hits - items),
                            len(blocks),
                            len(blocks - groups),
                        )
                    )
    out = [
        "**Completed decisions after the tool correction.** Compare with Joint for the same file. Comparisons cover the last four exhibits. All panels require replay in both orders. Keep search and reading separate.",
        "",
        "| File | Rule | Task | Correct | Groups | Gained | Lost | Groups gained | Groups lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if effects:
        out.extend(
            [
                "First calls require the correct tool and argument. Unneeded counts reading questions with an unnecessary initial call.",
                "",
                "| File | Rule | FACT /144 | WEB /48 | Unneeded /48 |",
                "|---|---|---:|---:|---:|",
                *effects,
                "",
                "On the 96 two-call searches, count correct first card requests. Classify the next move on those same starts. Both requires the correct month in the web request. Repeat means another card request. Other includes invalid actions and early answers.",
                "",
                "| File | Rule | Card /96 | Both | Repeat | Wrong month | Other |",
                "|---|---|---:|---:|---:|---:|---:|",
                *pairs,
                "",
            ]
        )
    return [
        *out,
        "Teacher successes missed by each deployment at each teacher token budget.",
        "",
        "| File | Rule | Task | Budget | Teacher | Missed | Teacher groups | Missed groups |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *mistakes,
        "",
        *ref.cost_table(costs),
    ]


def report(trial=trial):
    return [
        *fits(trial.f, transitions=trial.f is not f),
        *runs(t.BOUND, trial),
        *runs(t.TRANSFER, trial),
    ]
