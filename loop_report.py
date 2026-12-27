"""Allowlisted aggregates for fixed-token serial decisions, with paired losses."""

import json
from dataclasses import asdict

from inquiry import cases
from loop_tasks import OUT, SOURCE, puzzles
from loop_trial import SEEDS
from route_report import results as route_results
from skills_probe import LAB, digest
from teacher_report import paired_questions, scores, transitions
from training_sets import sets


def names():
    yield "teacher", "120B teacher"
    yield "base_plain", "Original"
    yield "base_repeat", "Replay"
    yield "base_boost", "Amplified"
    yield "base_full", "Full replay"
    for seed in SEEDS:
        for arm, name in (
            ("plain", "Single pass"),
            ("repeat", "Trained replay"),
            ("repeat", "Replay off"),
            ("boost", "Amplified"),
        ):
            suffix = "_off" if name == "Replay off" else ""
            yield f"loop_{arm}_{seed}{suffix}", f"{name} · {seed}"


def read(path):
    return json.loads(path.read_text())


def responses(questions, data):
    """Classify each pair by whether the model chose between its two known endpoints."""
    preds = {r["uid"]: r["pred"].strip().casefold() for r in data["rows"]}
    counts = [0] * 5
    for left, right in zip(questions[::2], questions[1::2], strict=True):
        a, b = preds[left.uid], preds[right.uid]
        x, y = left.answer.casefold(), right.answer.casefold()
        if x == y or left.uid.rsplit("-", 1)[0] != right.uid.rsplit("-", 1)[0]:
            raise ValueError("Unexpected pair")
        invalid = int(a not in (x, y)) + int(b not in (x, y))
        counts[4] += invalid
        if invalid:
            counts[3] += 1
        elif a == b:
            counts[2] += 1
        elif (a, b) == (x, y):
            counts[0] += 1
        else:
            counts[1] += 1
    return counts


def results():
    doc = [
        "# Reasoning with one output token",
        "",
        "Can a dense student follow more steps by revisiting the same weights? Each new map has two starting points, two answer choices and one correct destination per start. Both answers must be correct. Independent fair choices would solve about 16 pairs per column. Always picking the same option solves none.",
        "",
        "See the [experiment design](LOOP.md) for controls and [the longer reasoning tests](reports/inquiry.md) for the separate output-budget comparison. Only completed measurements appear below.",
        "",
    ]
    doc += route_results()
    spec = OUT / "selection.json"
    if not spec.exists():
        return "\n".join(doc)
    plan = read(spec)
    if (
        plan["calibration"] != digest(puzzles("map"))
        or plan["source"] != read(LAB / SOURCE / "export.json")["digest"]
    ):
        raise ValueError("Loop calibration mismatch")
    start = plan["start"]
    doc += [
        "## Where to repeat",
        "",
        f"The initial scan selected blocks {start} through {start + 5}, counting from zero. It compared three sites using the mean negative log probability of the correct next token on 48 calibration pairs. Lower is better. Only replay at one quarter strength entered selection. The original scored {plan['baseline']:.3f}. This screen measures prediction, before fitting or testing any new puzzles.",
        "",
        "| Blocks | Quarter replay | Amplify once | Full replay |",
        "|---|---:|---:|---:|",
    ]
    for pos in sorted({r["start"] for r in plan["scan"]}):
        row = {r["mode"]: r["loss"] for r in plan["scan"] if r["start"] == pos}
        doc.append(
            f"| {pos}–{pos + 5} | {row['repeat']:.3f} | {row['boost']:.3f} | {row['full']:.3f} |"
        )
    meta = {}
    for label, _ in names():
        path = OUT / label / "complete.json"
        if path.exists():
            record = read(path)
            if record["train"] != plan["train"] or record["start"] != start:
                raise ValueError("Different execution plan")
            meta[label] = record
    for split, title in (
        ("fresh", "New maps"),
        ("confirm", "New maps and changed wording"),
    ):
        questions = puzzles(split)
        rows = {}
        for label, _ in names():
            path = OUT / label / f"{split}.json"
            if (label == "teacher" or label in meta) and path.is_file():
                data = read(path)
                if data["budget"] != 1 or data["teacher"] != (label == "teacher"):
                    raise ValueError("Wrong output budget or model")
                binary, parts = paired_questions(questions, scores(data, questions))
                rows[label] = (binary, data)
        if not rows:
            continue
        doc += [
            "",
            f"## {title}",
            "",
            "Each distance has 64 pairs. Training stops at four moves. The six-move column tests longer paths. Time covers 640 batched prompts including prompt processing after warmup. Single-query latency is the median over ten warm runs. Peak GiB is allocated Torch GPU memory during the batched student test. The teacher uses a different runtime. Missed pairs are those the teacher alone got right in each comparison.",
            "",
            "| Model | Visits | 1 | 2 | 3 | 4 | 6 | Pairs / 320 | Missed | Seconds | Single ms | Peak GiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for label, name in names():
            if label not in rows:
                continue
            binary, run = rows[label]
            vals = [sum(binary[k] for k in parts[f"hop{i}"]) for i in (1, 2, 3, 4, 6)]
            missed = (
                sum(v and not binary[k] for k, v in rows["teacher"][0].items())
                if "teacher" in rows
                else "—"
            )
            cells = [
                name,
                meta.get(label, {}).get("visits", "—"),
                *vals,
                sum(vals),
                missed,
                f"{run['seconds']:.1f}",
                f"{run['single_ms']:.1f}",
                f"{run['peak_gib']:.2f}" if run["peak_gib"] is not None else "—",
            ]
            doc.append("| " + " | ".join(map(str, cells)) + " |")
        doc += [
            "",
            "The first four columns below partition all 320 pairs. A repeated choice stays the same after the start changes. A reversed pair chooses the opposite destination both times. An outside answer can be another station or a formatting error. The last column counts individual responses outside the two stations on offer.",
            "",
            "| Model | Both correct | Both reversed | Repeated choice | Any outside | Outside / 640 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for label, name in names():
            if label not in rows:
                continue
            binary, run = rows[label]
            counts = responses(questions, run)
            if counts[0] != sum(binary.values()):
                raise ValueError("Pair diagnostic disagreement")
            doc.append("| " + name + " | " + " | ".join(map(str, counts)) + " |")
        compares = [
            ("base_plain", "base_repeat", "Untrained replay"),
            ("base_plain", "base_full", "Full replay"),
            ("base_boost", "base_repeat", "Amplification to replay"),
        ]
        for seed in SEEDS:
            target = f"loop_repeat_{seed}"
            compares += [
                (f"loop_plain_{seed}", target, f"Single pass to replay · {seed}"),
                (target + "_off", target, f"Same weights, enable replay · {seed}"),
                (f"loop_boost_{seed}", target, f"Amplification to replay · {seed}"),
            ]
        changes = [
            transitions(rows[a][0], rows[b][0], parts, name)
            for a, b, name in compares
            if a in rows and b in rows
        ]
        if changes:
            doc += [
                "",
                "Pairs are resampled within each distance, with 5,000 bootstrap draws. Intervals apply to this sample and seed. They do not establish equivalence.",
                "",
                "| Change | Gained | Lost | Net pp | 95% interval, pp |",
                "|---|---:|---:|---:|---:|",
                *changes,
            ]
    if "base_plain" in meta:
        doc += [
            "",
            "## Other abilities after training",
            "",
            "Prior problems and archive decisions are development checks. Each archive decision requires supporting evidence or a justified abstention. The serialized files store unique weights once. A separate execution plan specifies repeat visits. Each loss counts an original success that the trained student misses, regardless of offsetting gains.",
            "",
            "| Model | Earlier problems / 283 | Lost | Archive / 120 | Lost | Parameters, B | Weights, GB |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for label, name in names():
            path = OUT / label
            if label not in meta or not (path / "decisions.json").exists():
                continue
            prev = scores(read(path / "previous.json"), sets()["dev"])
            decisions = read(path / "decisions.json")
            if decisions["digest"] != digest([asdict(c) for c in cases("dev")]):
                raise ValueError("Changed archive")
            grounded = {r["uid"]: r["grounded"] for r in decisions["rows"]}
            if grounded.keys() != {r.uid for r in cases("dev")}:
                raise ValueError("Unmatched archive decisions")
            if label == "base_plain":
                original, archive = prev, grounded
            lost = sum(v and not prev[k] for k, v in original.items())
            missed = sum(v and not grounded[k] for k, v in archive.items())
            info = read(
                LAB
                / (SOURCE if label == "base_plain" else label.removesuffix("_off"))
                / "export.json"
            )
            if info["digest"] != meta[label]["identity"]:
                raise ValueError("Checkpoints changed")
            doc.append(
                f"| {name} | {sum(prev.values())} | {lost} | {sum(grounded.values())} | {missed} | {info['parameters'] / 1e9:.3f} | {info['bytes'] / 1e9:.3f} |"
            )
    return "\n".join(doc) + "\n"
