"""Publish only aggregate counts from autonomous research, reasoning and deployment checks."""

import json
from dataclasses import asdict
from pathlib import Path

from binding_report import results as binding_results
from challenge import challenge
from followups import followups, screen
from inquiry import ROOT, VARIANTS, cases, curriculum
from loop_report import results as loop_results
from map_report import results as map_results
from operand_report import results as operand_results
from policy_report import results as policy_results
from skills_probe import LAB, digest
from teacher_report import paired_questions, scores
from width_report import results as width_results

NAMES = {
    "teacher": "120B direct",
    "iq_baseline_1917": "3B before",
    "iq_program_1917": "Verified keys",
    "iq_varied_1917": "Varied corrections",
    "iq_varied_7093": "Varied corrections · seed 2",
    "iq_teacher_1917": "Raw teacher",
    "iq_answers_1917": "Final answers only",
    "iq_verified_1917": "Teacher successes",
    "iq_program_7093": "Verified keys · seed 2",
    "iq_teacher_7093": "Raw teacher · seed 2",
    "iq_answers_7093": "Final answers · seed 2",
    "iq_program_1917_Q6_K": "Keys · Q6_K",
    "iq_program_1917_Q4_K_M": "Keys · Q4_K_M",
    "iq_program_1917_Q3_K_M": "Keys · Q3_K_M",
    "strong": "120B guided",
    "strong-from_nemotron": "3B before · guided",
    "iq_guided_1917": "Guided teacher, direct student",
    "iq_guided_verified_1917": "Guided successes, direct student",
    "strong-iq_guided_1917": "Guided teacher and student",
    "strong-iq_guided_verified_1917": "Guided successes and student",
    "iq_guided_7093": "Guided teacher, direct student · seed 2",
    "iq_guided_verified_7093": "Guided successes, direct student · seed 2",
    "strong-iq_guided_7093": "Guided teacher and student · seed 2",
    "strong-iq_guided_verified_7093": "Guided successes and student · seed 2",
    "deliberate": "120B with 768-token budget",
    "core_guided_budget": "3B before 120B training · 768 tokens",
    "student_guided_budget": "3B after 120B training · 768 tokens",
    "reference_guided_budget": "3B after answer-key training · 768 tokens",
}


def load(path):
    return json.loads(path.read_text())


def result(name, part):
    if name in ("teacher", "strong", "deliberate") or name.startswith("strong-"):
        return ROOT / f"{name}-{part}.json"
    if name == "iq_baseline_1917" and part == "pairs":
        return LAB / "stress" / "from_nemotron.json"
    return ROOT / name / f"{part}.json"


def table(part):
    ref = cases(part)
    key = digest([asdict(r) for r in ref])
    n = len(ref) // 5
    lines = [
        f"Each column covers {n} organizations. Complete requires all five versions correct. A miss means the model failed where the teacher passed, counting individual versions. We report misses against the original instructions and the more explicit search instructions separately. On tasks where the teacher cannot start a search, its success count is a weak standard.",
        "",
        "| Model | Original | Flipped | Absent | Distraction | Supplied | Complete | Missed vs direct | Missed vs guided |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    comparison = []
    for teacher in ("teacher", "strong"):
        path = result(teacher, part)
        comparison.append(
            {r["uid"] for r in load(path)["rows"] if r["grounded"]}
            if path.is_file()
            else None
        )
    for name, title in NAMES.items():
        path = result(name, part)
        if not path.is_file():
            continue
        data = load(path)
        rows = data["rows"]
        assert data["digest"] == key and len(rows) == len(ref)
        assert {r["uid"] for r in rows} == {r.uid for r in ref}
        right = {r["uid"] for r in rows if r["grounded"]}
        counts = [
            sum(r["grounded"] for r in rows if r["variant"] == k) for k in VARIANTS
        ]
        complete = sum(
            all(f"{part}-{i}-{k}" in right for k in VARIANTS) for i in range(n)
        )
        counts.append(complete)
        counts.extend(
            len(ref_right - right) if ref_right is not None else "—"
            for ref_right in comparison
        )
        lines.append(f"| {title} | " + " | ".join(map(str, counts)) + " |")
    return lines + [""]


def budget_section(ch):
    from student_budget import TRIALS
    from teacher_report import transitions

    names = {
        "core": "Starting student",
        "from_nemotron": "120B answers",
        "from_reference": "Answer key",
    }
    tables = []
    for file in ("pairs.json", "retry.json"):
        groups = {}
        results = []
        for name, label in names.items():
            folder = ROOT / TRIALS[name]
            path = folder / file
            if not path.exists():
                continue
            data = load(path)
            answers = scores(data, ch)
            groups[name], parts = paired_questions(ch, answers)
            if file == "retry.json":
                old = load(folder / "pairs.json")
                scores(old, ch)
                fixed = {r["uid"]: r for r in old["rows"] if r["done"]}
                if (
                    data["retried"] != len(ch) - len(fixed)
                    or data["limit"] != 2048
                    or any(
                        r["uid"] in fixed and r != fixed[r["uid"]] for r in data["rows"]
                    )
                ):
                    raise ValueError("Unjustified retry")
            results.append(
                f"| {label} | {sum(groups[name].values())} | {sum(answers.values())} | {sum(not r['done'] for r in data['rows'])} |"
            )
        if file == "pairs.json" and len(groups) < len(names):
            return []
        if file == "pairs.json":
            tables += [
                "## What did training on the teacher add?",
                "",
                "The 120B teacher solved all 256 pairs at 768 tokens. Under the same output cap the starting student already solved 186. Training on the teacher’s answers added four net successes, with substantial changes in both directions. It gained 19 date pairs and lost nine, while it gained nine ordering pairs and lost 18. The effect on the total remains uncertain. An answer key performed at least as well on this sample.",
                "",
                "Each comparison resamples whole pairs within each of the four problem families, with 5,000 bootstrap draws. The interval describes uncertainty over these problems at a fixed training seed. It excludes training variability.",
            ]
        else:
            tables += [
                "## Did the student run out of tokens?",
                "",
                "Only questions without an end token at the 768-token cap are rerun, from the beginning, with up to 2,048 tokens. Every completed original answer stays fixed, including wrong answers. This is a diagnostic with extra compute. It uses a smaller batch and a preallocated attention cache, so numerical differences can change the generation. Each row appears after all its retries finish.",
            ]
            for name, label in names.items():
                folder = ROOT / TRIALS[name]
                if (folder / "partial.json").exists() and name not in groups:
                    sampled = load(folder / "partial.json")
                    original = load(folder / "pairs.json")
                    retry_rows = sampled["rows"]
                    pending = [r["uid"] for r in original["rows"] if not r["done"]]
                    if (
                        list(retry_rows) != pending[: len(retry_rows)]
                        or sampled["meta"]["digest"] != original["digest"]
                    ):
                        raise ValueError("Partial retry mismatch")
                    combined = [retry_rows.get(r["uid"], r) for r in original["rows"]]
                    scores({**original, "rows": combined}, ch)
                    finished = sum(r["done"] for r in retry_rows.values())
                    correct = sum(r["correct"] for r in retry_rows.values())
                    tables += [
                        "",
                        f"**In progress · {label}**. Retried {len(retry_rows)} of {len(pending)} unfinished responses. Of those retried, {finished} finished and {correct} were correct. Batches follow the original order, so this partial sample may favor one problem type.",
                    ]
        if results:
            tables += [
                "",
                "| Training | Pairs / 256 | Questions / 512 | Unfinished |",
                "|---|---:|---:|---:|",
                *results,
            ]
        if len(groups) == len(names):
            tables += [
                "",
                "| Change | Pairs gained | Pairs lost | Net pp | 95% interval, pp |",
                "|---|---:|---:|---:|---:|",
            ]
            for a, b in (
                ("core", "from_nemotron"),
                ("core", "from_reference"),
                ("from_reference", "from_nemotron"),
            ):
                tables.append(
                    transitions(
                        groups[a], groups[b], parts, names[a] + " → " + names[b]
                    )
                )
        tables.append("")
    return tables


def report():
    lines = [
        "# What the student still needs to learn",
        "",
        "In short-answer mode the teacher solved 158 of 256 hard reasoning pairs and its 3.22B student solved 10 before the new training. The teacher also struggled with the optional search command. These are separate problems. [See puzzles, games and research](reports/cognition.md), [the protocol](INQUIRY.md) and [the project objective](MISSION.md).",
        "",
        "Tables show completed measurements only. The study is ongoing. A result on the original 256 pairs can guide development. Further training informed by those results needs fresh confirmation.",
        "",
        "## Reasoning without tools",
        "",
        "Each column requires both variants correct on 64 pairs. The score for a date pair requires the model to distinguish the day before an anniversary from the anniversary itself. A teacher-only success is a pair the student missed. The two overlap columns use the teacher in the same decoding mode as the student. Extended runs enable deliberation with a 768-token cap instead of the direct 12-token cap. This changes both the mode and the budget.",
        "",
        "| Model | Groups | Years | Rank | Difference | Total | Teacher only | Student only |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ch = challenge()
    protocol_notes = []
    failed = ROOT / "student_budget" / "pairs.json"
    if failed.exists() and all(not r["pred"].strip() for r in load(failed)["rows"]):
        protocol_notes.append(
            "The first 768-token student run omitted the model’s default reasoning-format instructions. All 512 extracted final answers were empty. This run cannot establish reasoning ability. The repeat uses the native format instructions and the same questions and cap."
        )
    for name, title in NAMES.items():
        path = result(name, "pairs")
        if not path.exists():
            continue
        data = load(path)
        checked = scores(data, ch)
        if name.endswith("_guided_budget"):
            blank = sum(not r["pred"].strip() for r in data["rows"])
            unfinished = sum(not r["done"] for r in data["rows"])
            affected = {
                r["uid"].rsplit("-", 1)[0] for r in data["rows"] if not r["done"]
            }
            protocol_notes.append(
                f"**{title}** had {sum(checked.values())} correct individual responses out of 512. There were {blank} empty extracted answers and {unfinished} unfinished generations affecting {len(affected)} pairs. The score counts timeouts as failures. A longer budget may still give a wrong answer."
            )
            if blank == len(ch):
                continue
        binary, parts = paired_questions(ch, checked)
        right = {k for k, v in binary.items() if v}
        if name in ("teacher", "deliberate"):
            ref = right
        counts = [
            sum(binary[k] for k in parts[skill])
            for skill in ("rate", "anniversary", "rank", "difference")
        ]
        counts.extend([len(right), len(ref - right), len(right - ref)])
        lines.append(f"| {title} | " + " | ".join(map(str, counts)) + " |")
    lines += [
        "",
        "\n\n".join(protocol_notes),
        "",
        *budget_section(ch),
        "## Teaching material",
        "",
        "The teacher sees the best available preceding records at each training step. Only exact completed actions count as verified. A correct decision includes its report number. Both the original and verified-only imitations use the teacher’s own output. The verified-key control uses generated labels. The final-answer control repeats terminal states to match the training count.",
        "",
        "| Model | First query /128 | Second query /128 | Decision /640 | Total /896 |",
        "|---|---:|---:|---:|---:|",
    ]
    training = curriculum(cases("fit"))
    for name, filename in [
        ("120B direct", "demonstrations.json"),
        ("120B guided", "strong-demonstrations.json"),
    ]:
        if (ROOT / filename).exists():
            demo = load(ROOT / filename)
            assert demo["digest"] == digest(training)
            counts = [
                sum(
                    p["verified"]
                    for p, t in zip(demo["rows"], training, strict=True)
                    if t["kind"] == kind
                )
                for kind in ("search1", "search2", "answer")
            ]
            lines.append(
                f"| {name} | " + " | ".join(map(str, [*counts, sum(counts)])) + " |"
            )
    lines += [
        "",
        "The direct teacher had no verified first query. Copying only its correct examples would leave the student without any demonstrations of how to begin a search.",
        "",
    ]
    for part, title in [
        ("dev", "Development"),
        ("test", "Unseen products and prompts"),
        ("confirm", "Confirmation after locking the student"),
        ("blind", "New wording after the correction study"),
    ]:
        if (
            (not result("teacher", part).exists() and part != "blind")
            or (part == "blind" and not result("iq_program_1917", part).exists())
            or part == "confirm"
            and not result("iq_program_1917", part).exists()
        ):
            continue
        lines += [f"## {title}", "", *table(part)]
    lines += [
        "## Deployment cost and regression checks",
        "",
        "All rows in this table use the same dense architecture with 3,221,978,112 parameters. GGUF reduces precision, so a file reduction alone demonstrates no reduction in parameter count. Bytes cover the weight files. Runtime overhead and the local search index are extra. The earlier reasoning check uses 768 problems. Decisions count all 400 cases in the main search test, including 80 where evidence is supplied. Time covers the 400 calls and any follow-up searches for the GGUF, excluding startup, on the GB10.",
        "",
        "| Student | GB | Earlier reasoning | Grounded decisions | Search test seconds |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, title in NAMES.items():
        previous = result(name, "previous")
        if (
            name in ("teacher", "strong", "deliberate")
            or not previous.is_file()
            or not result(name, "test").is_file()
        ):
            continue
        completed = ROOT / name / "complete.json"
        saved = (
            LAB
            / ("from_nemotron" if name == "iq_baseline_1917" else name)
            / "export.json"
        )
        if not (completed.exists() or saved.exists()):
            continue
        meta = load(completed if completed.exists() else saved)
        seconds = meta.get("measurements", {}).get("test", 0)
        elapsed = f"{seconds:.1f}" if seconds else "—"
        decision = sum(r["grounded"] for r in load(result(name, "test"))["rows"])
        previous_correct = sum(r["correct"] for r in load(previous)["rows"])
        lines.append(
            f"| {title} | {meta['bytes'] / 1e9:.3f} | {previous_correct} | {decision} | {elapsed} |"
        )
    lines += followups()
    return "\n".join(lines) + "\n"


def versions(root):
    paths = [*root.glob("*.py"), *(root / "reports").glob("*.md")]
    return {file: file.stat().st_mtime_ns for file in paths}


def save_refresh(root, initial, pages, *, verified_through=None):
    # A refresh can take minutes. Discard an old rendering if a new program
    # or a manually verified checkpoint arrived while it was being computed.
    if initial != versions(root):
        raise SystemExit("A newer report or program arrived. Retry this refresh.")
    for name, content in pages.items():
        target = root / "reports" / (name + ".md")
        temporary = target.with_suffix(".md.partial")
        temporary.write_text(content)
        if verified_through is not None:
            import os

            os.utime(temporary, ns=(temporary.stat().st_atime_ns, verified_through))
        temporary.replace(target)


if __name__ == "__main__":
    from route_revision import report_identifiers

    root = Path.cwd()
    initial = versions(root)
    summary = report()
    with report_identifiers():
        cognition = screen()
    save_refresh(
        root,
        initial,
        {
            "inquiry": summary,
            "cognition": cognition,
            "activations": map_results(),
            "loop": loop_results(),
            "width": width_results(),
            "policy": policy_results(),
            "operands": operand_results(),
            "binding": binding_results(),
        },
    )
