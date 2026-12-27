"""Generate independent, matched teacher/student panels as earlier panels finish."""

import argparse
import time
from types import SimpleNamespace

from core_eval import SYSTEM
from extended_study import BATCH, LIMIT, configure, generate
from host_snapshot import fingerprint
from inquiry import write
from rolling_tasks import KINDS, panel
from route_transfer import load_checked
from skills_probe import LAB, digest
from teach_large import LargeTeacher
from teacher_report import paired_questions, scores
from transfer import fit
from width_study import ROOT, SEEDS, WIDTHS, label, parent, read

WAVES = ROOT / "waves"
ROLES = ("teacher", "original", "student", "distilled", "key")
BASE_LEVELS = {k: 4 for k in KINDS}


def adjust(level, hits, total):
    if hits * 10 >= 9 * total:
        return min(8, level + 1)
    if hits * 2 < total:
        return max(2, level - 1)
    return level


def levels(i):
    if i == 0:
        return BASE_LEVELS
    folder = WAVES / str(i - 1)
    spec = read(folder / "plan.json")
    old = spec["levels"]
    rows = panel(i - 1, "eval", old)
    perf, parts = paired_questions(rows, scores(read(folder / "teacher.json"), rows))
    return {
        k: adjust(old[k], sum(perf[x] for x in parts[k]), len(parts[k])) for k in KINDS
    }


def nominees(i):
    # Rotate target sizes and training seeds. Each comparison uses only earlier dev screens.
    width = WIDTHS[(i // len(SEEDS)) % len(WIDTHS)]
    seed = SEEDS[i % len(SEEDS)]
    return parent(seed), [
        label(seed, width, method) + suffix
        for method in ("context", "energy")
        for suffix in ("", "_keys", "_soft")
    ]


def pick(reference, candidates):
    def quality(name):
        ratios = [
            candidates[name][k] / max(1, reference[k])
            for k in ("reason", "archive", "pairs")
        ]
        return min(ratios), sum(ratios), name

    return max(candidates, key=quality)


def freeze(i):
    folder = WAVES / str(i)
    spec = folder / "plan.json"
    if spec.exists():
        return read(spec)
    original, options = nominees(i)
    student = pick(
        read(ROOT / original / "screen.json"),
        {name: read(ROOT / name / "screen.json") for name in options},
    )
    difficulty = levels(i)
    training = panel(i, "fit", difficulty)
    evaluation = panel(i, "eval", difficulty)
    if {r.prompt for r in training} & {r.prompt for r in evaluation}:
        raise ValueError("Duplicate prompts")
    record = {
        "original": original,
        "student": student,
        "levels": difficulty,
        "index": i,
        "seed": 99163 + i,
        "fit": digest(training),
        "eval": digest(evaluation),
        "limit": LIMIT,
    }
    for kind in ("original", "student"):
        record[kind + "_id"] = read(LAB / record[kind] / "export.json")["digest"]
    write(spec, record)
    return record


def next_panel():
    from campaign import Work, ready

    i = 0
    while all(ready(WAVES / str(i) / (role + ".json")) for role in ROLES):
        i += 1
    folder = WAVES / str(i)
    original, options = nominees(i)
    prerequisites = tuple(ROOT / n / "screen.json" for n in [original, *options])
    for role in ROLES:
        cmd = (
            ("./vllm-run", "memory_watch.py") if role == "teacher" else ("./torch-run",)
        )
        need = prerequisites if role == "teacher" else (folder / "teacher.json",)
        yield Work(
            f"wave-{i}-{role}",
            folder / (role + ".json"),
            (*cmd, "rolling_study.py", str(i), role),
            need,
        )


def training_rows(cases, teacher, use_gold):
    scores(teacher, cases)
    keyed = {r["uid"]: r for r in teacher["rows"]}
    records = []
    for case in cases:
        reply = keyed[case.uid]
        text = reply["pred"].strip()
        if reply["done"] and text and len(text) <= 32:
            records.append(
                {
                    "user": case.prompt,
                    "system": SYSTEM,
                    "gold": case.answer if use_gold else text,
                }
            )
    if not records:
        raise ValueError("No completed teacher answers")
    return records


def evaluate(engine, questions, dest, role, spec, step, model, fit_size):
    if dest.is_file():
        scores(read(dest), questions)
        return
    meta = {
        "model": model,
        "role": role,
        "protocol": digest(spec),
        "digest": digest(questions),
        "fit_size": fit_size,
    }
    partial = dest.with_suffix(".partial")
    data = read(partial) if partial.exists() else {**meta, "rows": [], "seconds": 0}
    if any(data[k] != v for k, v in meta.items()):
        raise RuntimeError("Partial generation mismatch")
    if [r["uid"] for r in data["rows"]] != [
        q.uid for q in questions[: len(data["rows"])]
    ]:
        raise RuntimeError("Invalid prefix")
    for j in range(len(data["rows"]), len(questions), step):
        tic = time.monotonic()
        data["rows"].extend(generate(engine, questions[j : j + step], LIMIT))
        data["seconds"] += time.monotonic() - tic
        write(partial, data)
        print(role, len(data["rows"]), round(data["seconds"], 1), flush=True)
    scores(data, questions)
    partial.replace(dest)


def run(index, role):
    spec = freeze(index)
    folder = WAVES / str(index)
    training = panel(index, "fit", spec["levels"])
    questions = panel(index, "eval", spec["levels"])
    if (
        digest(training) != spec["fit"]
        or digest(questions) != spec["eval"]
        or LIMIT != spec["limit"]
    ):
        raise ValueError("Panel drift")
    if role == "teacher":
        from infer import path_for

        engine = LargeTeacher(context=1536, memory_fraction=0.695)
        engine.thinking = True
        identifier = path_for("teacher").name
        evaluate(engine, training, folder / "fit.json", role, spec, 32, identifier, 0)
        evaluate(
            engine, questions, folder / "teacher.json", role, spec, 32, identifier, 0
        )
        return
    import torch

    mode = "original" if role == "original" else "student"
    engine, identity = load_checked(spec[mode])
    if spec[mode + "_id"] != identity:
        raise RuntimeError("Model identity mismatch")
    count = 0
    if role in ("distilled", "key"):
        teacher = read(folder / "fit.json")
        if teacher["protocol"] != digest(spec):
            raise RuntimeError("Changed source")
        data = training_rows(training, teacher, role == "key")
        torch.manual_seed(spec["seed"])
        engine.model.requires_grad_(False)
        settings = SimpleNamespace(seed=spec["seed"], rank=8, batch=16, lr=0.00012)
        merges = fit(engine, data, settings)
        for merge in merges:
            merge()
        identity = fingerprint(engine.model)
        count = len(data)
    configure(engine)
    evaluate(
        engine, questions, folder / (role + ".json"), role, spec, BATCH, identity, count
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int)
    parser.add_argument("role", choices=ROLES)
    a = parser.parse_args()
    run(a.index, a.role)
