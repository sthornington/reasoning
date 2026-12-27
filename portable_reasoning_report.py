"""Summarize matched capabilities on GB10 GGUF deployments without exposing examples."""

from binding_portable import SMALL_FORMATS
from followups import row
from infer import path_for
from portable_reasoning import BASELINE, checked, destination, formats, variants
from reasoning_guard import MODES, ROOT
from reasoning_guard_report import TITLES, errors, outcomes
from skills_probe import LAB
from width_study import read


def units(record, fp, mode):
    return {k: (won, cut) for k, _, won, cut in outcomes(record, fp, mode)}


def questions_only(panel):
    return {uid for k, (hits, _) in panel.items() if k != "game" for uid in hits}


def results():
    import matched_width
    import precision_patch
    import route_parent
    import trace_deploy

    expense = []
    questions = []
    performance = []
    comparison = []
    names = [(BASELINE, "Conditional", True), *((n, t, False) for n, t in variants())]
    names.extend(
        (n, t, False) for n, t in route_parent.candidates(route_parent.SEED).items()
    )
    names.extend((n, t, False) for n, t in matched_width.candidates().items())
    names.extend(
        (n, "Early compression · " + t, False)
        for n, t in trace_deploy.deployed().items()
    )
    references = {
        mode: units(
            read(ROOT / "teacher" / (mode + ".json")), path_for("teacher").name, mode
        )
        for mode in MODES
        if (ROOT / "teacher" / (mode + ".json")).is_file()
    }
    for mode in MODES:
        if mode not in references:
            continue
        teacher = references[mode]
        for name, title, cpu in names:
            previous = {}
            linked = {matched_width.name(k): k for k in matched_width.WIDTHS}
            origin = ROOT / linked.get(name, name) / (mode + ".json")
            if origin.exists():
                previous["Native"] = units(
                    read(origin),
                    matched_width.ORIGINALS[linked[name]][1]
                    if name in linked
                    else read(LAB / name / "export.json")["digest"],
                    mode,
                )
            deployments = list(formats(name, mode))
            if name == precision_patch.SOURCE and mode == "direct":
                deployments.extend("mixed-" + arm for arm in precision_patch.ARMS)
            for fmt in deployments:
                folder = destination(name, fmt, cpu)
                if not (folder / (mode + "-complete.json")).exists():
                    continue
                record, info = checked(name, fmt, mode, cpu)
                model = info["spec"]["weights"]
                cases = units(record, model["sha256"], mode)
                label = f"{title} · {fmt} · {'CPU' if cpu else 'GPU'}"
                correct, wrong, other, cuts, _ = errors(record)
                successes = questions_only(cases)
                target = questions_only(teacher)
                kept = [
                    len(successes & questions_only(references[m]))
                    if m in references
                    else "–"
                    for m in MODES
                ]
                questions.append(
                    row(
                        label,
                        mode,
                        correct,
                        wrong,
                        other,
                        cuts,
                        len(successes),
                        len(target - successes),
                        len(successes - target),
                        *kept,
                        sum(len(g["moves"]) == 2 for g in record["games"]),
                        len(cases["game"][0]),
                    )
                )
                calls = info["measurements"]
                gpu = info["buffers"]
                expense.append(
                    row(
                        label,
                        mode,
                        f"{model['parameters'] / 1e9:.3f}",
                        f"{model['bytes'] / 1e9:.3f}",
                        info["spec"]["slots"],
                        f"{sum(gpu.values()) / 1024:.2f}" if not cpu else "–",
                        f"{info['child_peak_kib'] / 2**20:.2f}",
                        round(sum(c[-1] for c in calls), 1) if calls else "–",
                        sum(c[1] for c in calls) if calls else "–",
                    )
                )
                for k, skill in TITLES.items():
                    limit = 24 if k == "game" else 16
                    target = teacher[k][0]
                    hits, cut = cases[k]
                    performance.append(
                        row(
                            label,
                            mode,
                            skill,
                            limit,
                            len(target),
                            len(hits),
                            len(hits & target),
                            len(target - hits),
                            len(hits - target),
                            cut,
                        )
                    )
                    prior = (
                        "Q4_K_M"
                        if fmt in SMALL_FORMATS or fmt.startswith("mixed-")
                        else ("BF16" if fmt != "BF16" else "Native")
                    )
                    if prior in previous:
                        before = previous[prior][k][0]
                        comparison.append(
                            row(
                                label,
                                mode,
                                skill,
                                prior,
                                len(before & hits),
                                len(before - hits),
                                len(hits - before),
                                len((before & target) - hits),
                            )
                        )
                previous[fmt] = cases
    lines = [
        "## Does reasoning survive standalone deployment?",
        "",
        "We run the same 224 questions and 24 interactive games on standalone GGUF files with llama.cpp on the GB10. The input token IDs come from the native student tokenizer. Every possible game history is covered. The limits are 24 or 768 generated tokens per response, including the end token. The long mode scores only the final answer. The 2.45B conditional CPU run is a separate control without the lookup transplant. It runs alongside the teacher, so timing cannot be compared with the GPU measurements.",
        "",
    ]
    if not expense:
        return [*lines, "Standalone measurements are pending.", ""]
    totals = [
        len(questions_only(references[m])) if m in references else "pending"
        for m in MODES
    ]
    lines += [
        f"Kept direct and Kept long track which of the teacher’s question pairs each student solves. The direct teacher solved {totals[0]} pairs and the deliberating teacher solved {totals[1]}. Only the column matching the student’s mode uses the same response budget. Lost and Student only use that matched budget. The last two columns count games with two legal tests and games won.",
        "",
        "| Model | Mode | Right /224 | Wrong in form | Other form | Cut | Pairs /112 | Lost | Student only | Kept direct | Kept long | Two tests | Won /24 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *questions,
        "",
        "The file column counts the GGUF alone. GPU buffers sum the model, compute and key-value cache allocations reported at startup. RSS is peak resident memory of the server process. These measures can overlap on unified memory. Seconds cover batched completion and decoding calls for the full panel, excluding startup. Tokens include the game calls. We omit timing on resumed panels.",
        "",
        "| Model | Mode | Params B | File GB | Slots | GPU buffers GiB | Server RSS GiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *expense,
        "",
        "Each question pair requires two correct replies. Each game requires the full sequence after the two tests. Kept and lost track specific teacher successes at the same limit. Student only counts other successes. Cut counts unfinished individual replies or games.",
        "",
        "| Model | Mode | Skill | Units | Teacher | Student | Kept | Lost | Student only | Cut |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *performance,
        "",
    ]
    if comparison:
        lines.extend(
            [
                "### Where do previously correct solutions disappear?",
                "",
                "The BF16 comparison changes runtime and file format. Q4_K_M compares against the matching BF16 file in the same runtime. Q3_K_M and Q2_K each compare directly with Q4_K_M from the same parent. Lost from teacher counts earlier successes shared with the teacher that disappear at this step.",
                "",
                "| Model | Mode | Skill | Compared with | Kept | Lost | Gained | Lost from teacher |",
                "|---|---|---|---|---:|---:|---:|---:|",
                *comparison,
                "",
            ]
        )
    return lines
