"""Report paired deployment losses under the same inference runtime."""

from collections import Counter

from dispatch_portable import BASE, COMPACT, FORMATS, NAMES, OUT, checked, matched
from dispatch_study import ROOT, outcomes
from followups import row, wins
from loop_tasks import puzzles
from teacher_report import paired_questions, scores
from training_sets import sets
from width_report import grounded, lost
from width_study import read


def stats(folder, info):
    dispatch = read(folder / "test.json")
    if dispatch["model"] != info["sha256"]:
        raise ValueError("Wrong lookup export")
    cases = outcomes(dispatch, "test")
    dev = sets()["dev"]
    questions = puzzles("fresh")
    data = read(folder / "fresh.json")
    tests = [
        cases[-1],
        scores(read(folder / "previous.json"), dev),
        grounded(folder / "decisions.json", "dev"),
        paired_questions(questions, scores(data, questions))[0],
    ]
    return tests, data["single_ms"]


def results():
    if not any(
        (BASE / name / "BF16/complete.json").exists() for name in (*NAMES, *COMPACT)
    ):
        return []
    rows, tools, invalid = [], [], []
    reference = read(OUT / "teacher/independent.json")["rows"]
    teacher = wins(reference, paired=True)
    teacher_cases = outcomes(read(ROOT / "teacher/test.json"), "test")[-1]
    for name, title in {**NAMES, **COMPACT}.items():
        baseline = None
        base_pairs = None
        for fmt in FORMATS:
            folder = BASE / name / fmt
            if not (folder / "complete.json").exists():
                continue
            info = checked(name, fmt)
            tests, latency = stats(folder, info)
            matched_data = matched(name, fmt, info)
            independent = matched_data["independent"]
            pairs = wins(independent, paired=True)
            if fmt == "BF16":
                baseline = tests
                base_pairs = pairs
            if baseline is None:
                raise ValueError("Missing BF16 control")
            record = [
                title,
                fmt,
                f"{info['parameters'] / 1e9:.3f}",
                f"{info['bytes'] / 1e9:.3f}",
                f"{sum(info['buffers'].values()) / 1024:.2f}",
                f"{latency:.1f}",
            ]
            for a, b in zip(baseline, tests, strict=True):
                record.extend((sum(b.values()), lost(a, b)))
            rows.append(row(*record, lost(teacher_cases, tests[0])))
            tools.append(
                row(
                    title,
                    fmt,
                    len(wins(independent, "facts")),
                    len(wins(independent, "web")),
                    len(wins(independent)),
                    len(pairs),
                    len(base_pairs - pairs),
                    len(teacher - pairs),
                    len(wins(matched_data["supplied"])),
                    len(wins(matched_data["staged"])),
                )
            )
            issues = Counter(
                r["issue"] for r in independent if r["first_action"] == "malformed"
            )
            keys = ("case", "arity", "name", "month", "answer")
            if sum(issues.values()) != sum(issues[k] for k in keys):
                raise ValueError("Unexpected command failure")
            invalid.append(row(title, fmt, *(issues[k] for k in keys)))
    return [
        "### Do tool decisions survive export and quantization?",
        "",
        "We serve each GGUF file locally with llama.cpp on GB10. GB measures the file. GiB sums model, KV cache and compute buffers for 16 slots. This excludes other process memory. Latency is median time for a one-token routing answer. Each Lost column counts successes lost relative to that model’s BF16 file. All requires all eight decisions in a fictional family. Miss counts families solved by the teacher and lost by the deployed model.",
        "",
        "| Model | Format | B params | GB | GiB | ms | All / 48 | Lost | Reason / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost | Miss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Each file also receives the same 24 MCP tasks and frozen records. Pairs require both independent decisions on the same record. Lost and Miss give paired losses against the corresponding BF16 file and the 120B teacher respectively. Read supplies both records. Staged supplies the tool sequence.",
        "",
        "| Model | Format | Card | Month | Independent | Pairs / 12 | Lost | Miss | Read | Staged |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *tools,
        "",
        "Malformed first actions by cause. A recognized verb can have the wrong capitalization, the wrong number of fields, an unknown name or an invalid month. Answer counts incorrectly formatted final decisions.",
        "",
        "| Model | Format | Case | Fields | Name | Month | Answer |",
        "|---|---|---:|---:|---:|---:|---:|",
        *invalid,
        "",
    ]
