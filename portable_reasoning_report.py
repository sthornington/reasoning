"""Summarize matched capabilities on GB10 GGUF deployments without exposing examples."""

from followups import row
from infer import path_for
from portable_reasoning import BASELINE, checked, destination, variants
from reasoning_guard import MODES, ROOT
from reasoning_guard_report import TITLES, outcomes
from skills_probe import LAB
from width_study import read


def units(record, fp, mode):
    return {k: (won, cut) for k, _, won, cut in outcomes(record, fp, mode)}


def results():
    expense = []
    performance = []
    comparison = []
    names = [(BASELINE, "Conditional", True), *((n, t, False) for n, t in variants())]
    for mode in MODES:
        ref = ROOT / "teacher" / (mode + ".json")
        if not ref.exists():
            continue
        teacher = units(read(ref), path_for("teacher").name, mode)
        for name, title, cpu in names:
            previous = {}
            origin = ROOT / name / (mode + ".json")
            if origin.exists():
                previous["Native"] = units(
                    read(origin), read(LAB / name / "export.json")["digest"], mode
                )
            for fmt in ("BF16", "Q4_K_M"):
                folder = destination(name, fmt, cpu)
                if not (folder / (mode + "-complete.json")).exists():
                    continue
                record, info = checked(name, fmt, mode, cpu)
                model = info["spec"]["weights"]
                cases = units(record, model["sha256"], mode)
                label = f"{title} · {fmt} · {'CPU' if cpu else 'GPU'}"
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
                    prior = "BF16" if fmt != "BF16" else "Native"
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
    lines += [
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
                "The BF16 comparison changes runtime and file format. Q4_K_M compares against the matching BF16 file in the same runtime. Lost from teacher counts earlier successes shared with the teacher that disappear at this step.",
                "",
                "| Model | Mode | Skill | Compared with | Kept | Lost | Gained | Lost from teacher |",
                "|---|---|---|---|---:|---:|---:|---:|",
                *comparison,
                "",
            ]
        )
    return lines
