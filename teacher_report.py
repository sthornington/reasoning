"""Generate public aggregate results from private local runs. Do not include raw logs."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from challenge import challenge
from distill_answers import training_examples
from paired import index
from skills_probe import LAB, digest
from training_sets import ACTIVE, DATA, sets

FAMILIES = "Groups | Years | Rank | Difference"
NAMES = {
    "core": "Starting student",
    "dense": "14B teacher",
    "nemotron": "120B teacher",
    "from_dense": "14B-trained · 1,534 examples",
    "from_core": "Self-trained student",
    "from_reference": "Student with answer key",
    "from_nemotron": "120B-trained student",
    "mac_base": "Starting student GGUF",
    "mac": "120B-trained GGUF",
}


def read(path):
    return json.loads(path.read_text())


def scores(data, cases):
    if data["digest"] != digest(cases) or len(data["rows"]) != len(cases):
        raise ValueError("Question set mismatch")
    keyed = {r["uid"]: r for r in data["rows"]}
    correct = {}
    for row in cases:
        r = keyed[row.uid]
        value = bool(
            r["done"] and r["pred"].strip().casefold() == row.answer.casefold()
        )
        if row.domain != r["domain"] or r["correct"] != value:
            raise ValueError("Score mismatch")
        correct[row.uid] = int(value)
    return correct


def by_family(cases):
    parts = defaultdict(list)
    for row in cases:
        parts[row.domain].append(row.uid)
    return parts


def paired(a, b, parts, draws=5000):
    keys = [k for g in parts.values() for k in g]
    if set(keys) != a.keys() or a.keys() != b.keys() or len(keys) != len(a):
        raise ValueError("Unpaired answers")
    changes = [[b[k] - a[k] for k in g] for g in parts.values()]
    gains = sum(g.count(1) for g in changes)
    losses = sum(g.count(-1) for g in changes)
    rng = random.Random(135900)
    samples = sorted(
        sum(sum(rng.choices(g, k=len(g))) for g in changes) for _ in range(draws)
    )
    lo, hi = samples[draws // 40], samples[-draws // 40 - 1]
    return gains, losses, *(100 * x / len(a) for x in (gains - losses, lo, hi))


def transitions(a, b, parts, name):
    gains, lost, pct, lo, hi = paired(a, b, parts)
    return f"| {name} | {gains} | {lost} | {pct:+.1f} | {lo:+.1f} to {hi:+.1f} |"


def gap(base, teacher, student):
    lead = sum(teacher.values()) - sum(base.values())
    if lead <= 0:
        return "n/a"
    return f"{(sum(student.values()) - sum(base.values())) / lead:.1%}"


def score_row(label, values, parts):
    results = [sum(values[k] for k in parts[group]) for group in ACTIVE]
    return (
        f"| {label} | "
        + " | ".join(map(str, results))
        + f" | {sum(results)} | {sum(results) / len(values):.1%} |"
    )


def header(name="Model", end="Accuracy"):
    return [
        f"| {name} | {FAMILIES} | Total | {end} |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]


def change_header():
    return [
        "| Change | Gained | Lost | Net points | 95% interval |",
        "|---|---:|---:|---:|---:|",
    ]


def repeated_changes(matched, keys):
    """Match the same test item across both teacher choices and both training seeds."""
    if len(matched) != 2 or matched[0][0] == matched[1][0]:
        raise ValueError("Expected two distinct seeds")
    _, small, large = matched[0]
    _, other_small, other_large = matched[1]
    if not small.keys() == large.keys() == other_small.keys() == other_large.keys():
        raise ValueError("Different test items")
    keys = list(keys)
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated test item")
    changes = [(large[k] - small[k], other_large[k] - other_small[k]) for k in keys]
    return (
        len(keys),
        changes.count((1, 1)),
        changes.count((-1, -1)),
        changes.count((1, -1)) + changes.count((-1, 1)),
        sum(bool(a) != bool(b) for a, b in changes),
        changes.count((0, 0)),
    )


def repeat_table(matched, parts, hard, hard_parts, teachers):
    if len(matched) != 2 or len(hard) != 2:
        return []
    lines = [
        "## Did changing teachers help on the same questions twice?",
        "",
        "For each seed, compare the same student's answers after training with the 120B and 14B teachers. A gain means only the 120B-trained student was right. A loss means only the 14B-trained student was right. Both seeds must show the same change on the same item to count as repeated. Opposite means the direction flipped. One seed means only one comparison changed correctness. Neither means the teacher choice made no difference to correctness at either seed.",
        "",
        "| Test | Items | Repeated gains | Repeated losses | Opposite | One seed | Neither |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, runs, groups in [
        ("Short answers", matched, parts),
        ("Hard pairs", hard, hard_parts),
    ]:
        for family, label in zip(ACTIVE, FAMILIES.split(" | "), strict=True):
            counts = repeated_changes(runs, groups[family])
            lines.append(f"| {name}, {label} | " + " | ".join(map(str, counts)) + " |")
        total = repeated_changes(runs, runs[0][1])
        lines.append(f"| {name}, all | " + " | ".join(map(str, total)) + " |")
    lines += [
        "",
        "A hard pair requires both responses to be correct. The harder prompts also change wording and difficulty. These are retrospective counts on the same questions under two training seeds, with one starting checkpoint. The two runs share the teachers' training answers.",
        "",
    ]
    if "dense" in teachers and "nemotron" in teachers:
        lines += [
            "### How many of the stronger teacher's successes survived both runs?",
            "",
            "Group the short questions by which teachers solved them independently. Both, one and neither count how often the two 120B-trained students solved the same question. The last two columns compare them against the corresponding 14B-trained students as above. Only a repeated gain requires that both 14B-trained students failed.",
            "",
            "| Teacher successes | Items | Both | One | Neither | Repeated gains | Repeated losses |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        s, t = teachers["dense"], teachers["nemotron"]
        for label, small in (
            ("120B only", 0),
            ("Both teachers", 1),
            ("All 120B", None),
        ):
            keys = [k for k in t if t[k] and (small is None or s[k] == small)]
            n, gains, losses, *_ = repeated_changes(matched, keys)
            kept = [sum(large[k] for _, _, large in matched) for k in keys]
            counts = (n, kept.count(2), kept.count(1), kept.count(0), gains, losses)
            lines.append(f"| {label} | " + " | ".join(map(str, counts)) + " |")
        lines.append("")
    return lines


def check_training(label, fit):
    metadata = read(LAB / label / "training.json")
    args = metadata["settings"]
    rows = training_examples(args["source"], fit)
    if (
        metadata["uid_digest"] != digest([r["uid"] for r in rows])
        or metadata["fit_digest"] != digest(rows)
        or metadata["rows"] != len(rows)
    ):
        raise ValueError(f"{label} fit changed")
    return metadata["uid_digest"], tuple(
        args[k] for k in ("seed", "batch", "lr", "rank", "scale")
    )


def paired_questions(cases, answers):
    by_pair = defaultdict(list)
    groups = defaultdict(list)
    for row in cases:
        key = row.uid.rsplit("-", 1)[0]
        if not by_pair[key]:
            groups[row.domain].append(key)
        by_pair[key].append(answers[row.uid])
    if not all(len(pair) == 2 for pair in by_pair.values()):
        raise ValueError("Incomplete stress pair")
    return {k: int(all(v)) for k, v in by_pair.items()}, groups


def guard_row(name, data, origin):
    summary = data["summary"]
    if summary["digest"] != origin["summary"]["digest"]:
        raise ValueError("Changed guard questions")
    groups = index({**data, "instructions": [], "losses": data.get("losses", [])})
    totals = [
        sum(groups[k].values())
        for k in ("reason", "complete", "missing", "omitted", "query", "search")
    ]
    nll = f"{summary['nll']:.4f}" if "nll" in summary else "—"
    return f"| {name} | " + " | ".join(map(str, totals)) + f" | {nll} |"


def study(final=True):
    groups = sets()
    cases = groups["test"]
    parts = by_family(cases)

    def present(path):
        if path.exists():
            return True
        if final:
            raise FileNotFoundError(path)
        return False

    paths = {k: DATA / k / "test.json" for k in ("core", "dense", "nemotron")}
    for label in ("from_core", "from_reference", "from_nemotron"):
        paths[label] = LAB / label / "reload-test.json"
    for label in ("mac_base", "mac"):
        paths[label] = LAB / label / "test.json"
    runs = {k: scores(read(path), cases) for k, path in paths.items() if present(path)}
    training = [check_training(k, groups["fit"]) for k in runs if k.startswith("from_")]
    assert len(set(training)) == 1
    base = runs["core"]
    teacher = runs["nemotron"]
    student = runs["from_nemotron"]
    eligible = {k for k in base if teacher[k] and not base[k]}
    portable = runs["mac"]
    right = sum(teacher.values())
    same = sum(teacher[k] and portable[k] for k in teacher)
    lines = [
        "# Which answers transferred to the small model?",
        "",
        f"The 2.81 GB model solved {same} of the {right} questions the teacher got right. It missed {right - same} and solved {sum(portable.values()) - same} that the teacher missed. This is a substantial remaining gap on the four skills alone. It falls short of [our goal of conserving intelligence](MISSION.md).",
        "",
        f"The dense 3.22B student closed {gap(base, teacher, student)} of the 120B teacher’s lead on four short-answer tasks. It solved {sum(student[k] for k in eligible)} of the {len(eligible)} questions where the teacher succeeded and the original student failed. It also lost some previously correct answers. The net change counts both effects.",
        "",
    ]
    if not final:
        lines += [
            "**Interim results.** Further comparisons are running. Each table includes completed evaluations only.",
            "",
        ]
    lines += [
        "## Four new problem templates",
        "",
        "Each skill has 192 test questions. Groups requires multiplication followed by subtraction. Years counts full years between dates. Rank asks for an interior position in an ordering. Difference asks for the margin after adding a bonus. See the [experimental design](CONDENSE.md) for the split and budget.",
        "",
        *header(),
    ]
    for label, values in runs.items():
        lines.append(score_row(NAMES[label], values, parts))
    lines += [
        "",
        "The starting student had already received the earlier 3B curriculum. The self-trained, answer-key and 120B-trained students each saw the same 1,536 prompts once, with identical initialization, batch order and optimizer. They differ only in the source of the target answer. The answer key is generated by the program. We kept incorrect predictions during imitation. The 14B and 120B teachers are shown as context, without further training.",
        "",
        "## Overlap with teacher successes",
        "",
        "For each model, count questions answered correctly by both it and the 120B teacher. This distinguishes retained successes from a similar score on different questions. The fraction only describes these questions.",
        "",
        "| Model | Both correct | Teacher alone | Student alone | Share of teacher successes |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, values in runs.items():
        if label in ("dense", "nemotron"):
            continue
        both = sum(teacher[k] and values[k] for k in teacher)
        lines.append(
            f"| {NAMES[label]} | {both} | {right - both} | {sum(values.values()) - both} | {both / right:.1%} |"
        )
    lines += [
        "",
        "## How often did training help or hurt?",
        "",
        *change_header(),
    ]
    for label, left, right in [
        ("120B teacher to trained GGUF", "nemotron", "mac"),
        ("Starting student to 120B-trained", "core", "from_nemotron"),
        ("Self-trained to 120B-trained", "from_core", "from_nemotron"),
        ("Answer key to 120B-trained", "from_reference", "from_nemotron"),
        ("Starting GGUF to 120B-trained GGUF", "mac_base", "mac"),
        ("120B-trained BF16 to GGUF", "from_nemotron", "mac"),
    ]:
        if left in runs and right in runs:
            lines.append(transitions(runs[left], runs[right], parts, label))
    lines += [
        "",
        "Gains and losses count changes in correctness on the same question. Net points are percentage points. The intervals resample paired questions within each skill 5,000 times, with the same four templates. They measure uncertainty across these generated cases. They do not cover new templates, training runs or other kinds of reasoning. The BF16 and GGUF comparison includes a change of runtime.",
        "",
        "## Evidence and search after training",
        "",
        "| Student | Reasoning /256 | All four /256 | Wrong subject /256 | Omitted /256 | Query /128 | Supported /128 | NLL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    guard0 = read(LAB.parent / "audit" / "p8352.json")
    lines.append(guard_row(NAMES["core"], guard0, guard0))
    for label in (
        "from_core",
        "from_reference",
        "from_nemotron",
        "from_dense",
        "mac_base",
        "mac",
    ):
        path = LAB / label / "guard.json"
        if present(path):
            lines.append(guard_row(NAMES[label], read(path), guard0))
    lines += [
        "",
        "This reuses the [earlier audit](reports/audit.md). All four means the student follows the supplied and changed facts and abstains both when the record names a different subject and when it is absent. The search test supplies the first record and a clue. Supported answers require both retrieval of the next record and a correct answer. Native language loss is mean negative log likelihood on the same 64 blocks of 256 tokens. Lower is better. The portable test measures generation only.",
        "",
    ]
    matched = []
    for seed in (1917, 7093):
        small = "from_dense" if seed == 1917 else f"paired_dense_{seed}"
        large = f"paired_nemotron_shared_{seed}"
        a_path = LAB / small / ("reload-test.json" if seed == 1917 else "test.json")
        b_path = LAB / large / "test.json"
        if present(a_path) and present(b_path):
            assert check_training(small, groups["fit"]) == check_training(
                large, groups["fit"]
            )
            matched.append(
                (seed, scores(read(a_path), cases), scores(read(b_path), cases))
            )
    if matched:
        lines += [
            "## Does a larger teacher yield a better student?",
            "",
            "The 14B teacher did not finish two training answers. For this follow-up we retrained both students using the same 1,534 completed prompts, including mistakes. The student always starts at the same 3.22B checkpoint. The seed changes adapter initialization and example order. The 14B teacher is dense, while the 120B teacher activates about 12B parameters per token. Teacher architecture, pretraining, tokenizer and precision also differ. This comparison cannot isolate the effect of parameter count.",
            "",
            *header("Teacher and seed"),
        ]
        for seed, a, b in matched:
            lines.extend(
                [
                    score_row(f"14B · {seed}", a, parts),
                    score_row(f"120B · {seed}", b, parts),
                ]
            )
        lines += ["", *change_header()]
        for seed, a, b in matched:
            lines.append(transitions(a, b, parts, f"14B to 120B · {seed}"))
        lines += [
            "",
            "Only the 14B-trained student for seed 1917 in this follow-up was reloaded from a saved model. The remaining follow-up scores are measured immediately after merging the updated weights. The 1,536-example main comparison above has separate reload checks.",
            "",
        ]
    stress = challenge()
    stress_runs = {}
    for label in (
        "core",
        "query",
        "value",
        "early",
        "late",
        "from_nemotron",
        "restored",
        "mac_base",
        "mac",
    ):
        path = LAB / "stress" / f"{label}.json"
        if present(path):
            stress_runs[label] = scores(read(path), stress)
    if "restored" in stress_runs:
        assert stress_runs["core"] == stress_runs["restored"]
        lines += [
            "## Can an edit handle a small change to the problem?",
            "",
            "This exploratory follow-up was designed after the first results. Each column contains 64 pairs. A point requires both answers in a pair to be correct. We varied occupied parking spaces by one with larger multiplicands, used the day before and the day of a lease anniversary, changed which rank was requested with mixed faster and slower clues, and changed an apple harvest by one with larger counts.",
            "",
            "We checked every named parameter against the starting model. The only differences are the attention query and value matrices in 26 layers. We copied one group of learned matrices at a time into a fresh copy of the starting student. Early and late refer to layers 0–12 and 13–25. Each partial copy leaves the remaining weights at their original values. Restoring all originals reproduced every starting answer.",
            "",
            *header("Matrices copied", "Pairs correct"),
        ]
        labels = {
            **NAMES,
            "query": "Queries only",
            "value": "Values only",
            "early": "Early half only",
            "late": "Late half only",
        }
        pairs = {}
        for label, answers in stress_runs.items():
            if label == "restored":
                continue
            pairs[label], parts2 = paired_questions(stress, answers)
            lines.append(score_row(labels[label], pairs[label], parts2))
        lines += [
            "",
            *change_header(),
            transitions(
                pairs["core"], pairs["from_nemotron"], parts2, "BF16 before to after"
            ),
        ]
        if "mac" in pairs and "mac_base" in pairs:
            lines.append(
                transitions(
                    pairs["mac_base"], pairs["mac"], parts2, "GGUF before to after"
                )
            )
        lines += [
            "",
            "The value-only intervention had the most complete pairs among the four partial copies. It still solved just 17 of 256. This is an exploratory observation across several comparisons. It needs confirmation before selecting an edit. Query and value effects can interact, so the partial effects cannot be added together. The intervention does not separate world knowledge from reasoning.",
            "",
        ]
    if matched:
        extra = []
        hard = []
        hard_parts = None
        for seed, _, _ in matched:
            paths = {
                "14B": LAB / "stress" / "from_dense.json"
                if seed == 1917
                else LAB / f"paired_dense_{seed}" / "challenge.json",
                "120B": LAB / f"paired_nemotron_shared_{seed}" / "challenge.json",
            }
            if not all(present(path) for path in paths.values()):
                continue
            results = {}
            for teacher_name, path in paths.items():
                answers = scores(read(path), stress)
                result, groups = paired_questions(stress, answers)
                if hard_parts is not None and hard_parts != groups:
                    raise ValueError("Changed stress groups")
                hard_parts = groups
                results[teacher_name] = result
                extra.append(score_row(f"{teacher_name} · {seed}", result, groups))
            hard.append((seed, results["14B"], results["120B"]))
        if extra:
            lines += [
                "## Changing teachers on the harder pairs",
                "",
                "Both students in each comparison had the same 1,534 prompts. These are the same hard pairs used in the weight intervention. A [subsequent study](reports/inquiry.md) measures the 120B teacher on those pairs.",
                "",
                *header("Teacher and seed", "Pairs correct"),
                *extra,
                "",
                *repeat_table(matched, parts, hard, hard_parts, runs),
            ]
    lines += [
        "## Limits",
        "",
        "Answers are short and greedy with a 12-token limit. We have one held-out wording per skill in the main test. It remains possible that much of the gain reflects learning how to express a result or which operation a prompt requests. Nothing here demonstrates general reasoning parity, independent research ability, Mac speed, or successful transfer from a trillion-parameter model. [Try the portable file locally](MAC.md).",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interim", action="store_true")
    args = parser.parse_args()
    result = study(not args.interim)
    Path("reports/transfer.md").write_text(result)
