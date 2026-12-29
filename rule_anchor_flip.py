"""Crossed rule changes with no supplied work, plus a separate action ledger."""

import sys

import rule_anchor_trial as trial
import rule_anchor_turn as turn
import rule_report
import rule_switch as switch
from binding_portable import checksum
from followups import row
from width_study import read

ROOT = turn.ROOT / "switch"
BASE = "intact"
RESET = "back"
REFERENCE = (BASE, turn.PARENT, "shuffled")
ARMS = (*REFERENCE, *turn.ARMS, RESET)
TEACHER = "teacher"
SKILLS = switch.DOMAINS


def marker(name):
    if name not in ARMS:
        raise ValueError("Unexpected trial")
    return ROOT / (name + ".json")


def job(name):
    from campaign import Work

    deps = [switch.INPUTS, switch.marker(TEACHER), trial.anchor.DONE]
    if name in turn.ARMS:
        deps.append(turn.DONE)
    if name != BASE:
        deps.append(marker(BASE))
    if name == RESET:
        deps.extend(marker(k) for k in ARMS[1:-1])
    return Work(
        "anchor-flip-" + name,
        marker(name),
        (*trial.job("during", "fresh").command[:-3], "rule_anchor_flip.py", name),
        tuple(deps),
    )


def inputs():
    qs = switch.validate_cases()["eval"]
    ids = switch.cached("eval", "deliberating")
    seen = {
        tuple(p)
        for step in trial.anchor.material()[0]
        for group in step
        for p, _ in group
    }
    held = {tuple(p) for p in ids.values()}
    if len(held) != 96 or seen & held:
        raise ValueError("Contaminated or duplicated puzzles")
    return qs, [], ids


def config(name):
    marker(name)
    plan = switch.spec(switch.INTACT)
    teacher, _ = switch.checked(TEACHER)
    if (
        plan["model"] != trial.anchor.config()["model"]
        or plan["mode"] != "reserve"
        or plan["budget"] != 768
        or teacher["plan"]["budget"] != plan["budget"]
        or plan["cases"] != teacher["plan"]["cases"]
    ):
        raise ValueError("Unmatched tasks or budgets")
    result = {
        **plan,
        "role": "anchor-flip-" + name,
        "runtime": trial.c.m.runtime.checked(),
        "teacher_result": teacher["checksum"],
    }
    if name not in (BASE, RESET):
        study, _ = trial.family(name)
        result["adapter"] = study.checked()[name]["sha256"]
    return result


def outcomes(qs, doc, hits):
    output = {}
    for domain in SKILLS:
        ref = rule_report.scored(qs, doc, hits, domain)
        if ref["n"] != 12:
            raise ValueError("Expected twelve complete families")
        by_axis = []
        for axis in (1, 2):
            wins = set()
            for j in range(0, len(qs), 4):
                if qs[j].domain != domain:
                    continue
                for i in range(4):
                    if (
                        i < (i ^ axis)
                        and hits[qs[j + i].uid]
                        and hits[qs[j + (i ^ axis)].uid]
                    ):
                        wins.add(qs[j + i].uid)
            by_axis.append(wins)
        if list(map(len, by_axis)) != ref["scores"][2:4]:
            raise ValueError("Different axis grouping")
        output[domain] = {
            "Answers": ref["hits"],
            "Rule": by_axis[0],
            "Clues": by_axis[1],
            "Family": ref["groups"],
        }
    return output


def checked(name, file=None):
    qs = inputs()[0]
    if name == TEACHER:
        doc, hits = switch.checked(TEACHER)
    else:
        doc = read(file or marker(name))
        hits, _, _ = switch.live.check_panel(doc, config(name), qs, [])
    if doc["games"]:
        raise ValueError("Unexpected games")
    return doc, outcomes(qs, doc, hits)


def run(name):
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(name)
    model = trial.anchor.m.layer_trial.file_info(trial.anchor.MODEL)[0]
    edit = trial.family(name)[0].path(name) if "adapter" in cfg else None
    if checksum(model) != cfg["model"] or (edit and checksum(edit) != cfg["adapter"]):
        raise ValueError("Wrong deployment")
    dest = marker(name)
    tmp = dest.with_suffix(".pending.json")
    switch.live.run_plan(
        tmp,
        cfg,
        model_path=model,
        executable=trial.c.m.runtime.SERVER,
        adapter=edit,
        panel_inputs=inputs(),
    )
    if cfg != config(name) or checksum(model) != cfg["model"]:
        raise ValueError("Changed reference")
    _, scores = checked(name, tmp)
    tmp.replace(dest)
    print("Verified", name, {d: len(scores[d]["Family"]) for d in SKILLS})


def summary():
    if not turn.DONE.exists():
        return []
    files = turn.checked()
    meta = read(turn.DONE)["data"]
    norms = max(abs(v[i] - 1) for v in meta["geometry"] for i in (1, 4))
    distance = max(abs(v[2] - v[5]) for v in meta["geometry"])
    rows = []
    for name in (turn.PARENT, *turn.ARMS):
        rec = files[name] if name in files else trial.anchor.checked()[name]
        changes = [v[1] for v in rec["predictions"]]
        rows.append(
            row(
                name,
                4 if name not in turn.EDITS else 8,
                f"{rec['bytes']:,}",
                sum(changes[:4]),
                sum(changes[4:]),
            )
        )
    return [
        "### Can we isolate the effect of matching calculations to names?",
        "",
        f"The [work assignment control](ACTIVATIONS.md#did-the-correct-intermediate-calculations-teach-the-protected-student) reassigns calculation fields in {meta['changes']} responses, preserving their tokens, prompts and correct final answers. During uses valid calculations. Away and Toward take equal steps from During along the component of Rotated perpendicular to During. Across all sixteen layers, the largest relative difference in update norm from During was {norms:.6f}. The largest difference between step lengths in units of the original change was {distance:.6f}.",
        "",
        "Changes count leading predictions that differ from the unedited student given the original calculation prefixes. The byte counts cover only the adapter.",
        "",
        "| File | Rank | Bytes | Protected changes | Reserved changes |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    done = [k for k in ARMS if marker(k).exists()]
    if not done:
        return []
    scores = {}
    ledgers = []
    changes = []
    timing = []
    docs = {}
    for name in (TEACHER, *done):
        doc, current = checked(name)
        docs[name] = doc
        scores[name] = current
        for skill in SKILLS:
            ledgers.append(row(name, skill, *[len(s) for s in current[skill].values()]))
        seconds = sum(s for s, _ in doc["calls"])
        timing.append(
            row(
                name,
                sum(r["length"] for r in doc["rows"]),
                f"{seconds:.2f}",
                f"{sum(doc['buffers'].values()):,.2f}" if name != TEACHER else "—",
            )
        )
    for name in done:
        controls = [BASE] if name != BASE else []
        if name == "during":
            controls.extend(k for k in ("shuffled", "rotated") if k in scores)
        if name in turn.EDITS:
            controls.append("during")
        if name == "away" and "toward" in done:
            controls.append("toward")
        for control in controls:
            if control not in scores:
                continue
            for skill in SKILLS:
                for measure, solved in scores[name][skill].items():
                    target = scores[TEACHER][skill][measure]
                    old = scores[control][skill][measure]
                    changes.append(
                        row(
                            name,
                            control,
                            skill,
                            measure,
                            len(solved - old),
                            len(old - solved),
                            len(target & solved),
                            len(target - solved),
                            len((solved - old) & target),
                            len((old - solved) & target),
                        )
                    )
    note = []
    if RESET in done:
        changed = sum(
            a["pred"] != b["pred"] or a["done"] != b["done"]
            for a, b in zip(docs[BASE]["rows"], docs[RESET]["rows"], strict=True)
        )
        note = [
            f"After removing the edits, {changed} of 96 final replies differed from the unedited rerun.",
            "",
        ]
    return [
        "### Does the protected student track both changes to the rule?",
        "",
        "On this [previously studied panel](ACTIVATIONS.md#did-the-correct-intermediate-calculations-teach-the-protected-student), each of twelve families has four questions. Rule counts pairs solved when the requested truth count or slot assignment changes. Clues counts pairs solved when the statements reverse or the letter clues swap. Each change separately switches the correct answer. Both together preserve it. A family win requires all four answers, with no supplied work. All models have up to 768 tokens per question. The students reserve space for a final answer.",
        "",
        "| File | Skill | Answers /48 | Rule /24 | Clues /24 | Families /12 |",
        "|---|---|---:|---:|---:|---:|",
        *ledgers,
        "",
        "| File | Reference | Skill | Measure | Gained | Lost | Teacher kept | Teacher missed | Teacher gains | Teacher losses |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
        *note,
        "Timing sums generation calls. Memory covers reported student inference buffers.",
        "",
        "| File | Tokens | Seconds | MiB |",
        "|---|---:|---:|---:|",
        *timing,
        "",
    ]


if __name__ == "__main__":
    run(*sys.argv[1:])
