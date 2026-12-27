"""Bounded-cache comparison across reasoning budgets, with checkpoints per batch."""

import argparse
import json
import time
from contextlib import nullcontext

from challenge import challenge
from core_eval import SYSTEM
from infer import path_for
from inquiry import write
from loop_tasks import SOURCE
from loop_trial import layout
from route_transfer import load_checked
from skills_probe import LAB, digest
from teacher_report import scores
from width_study import ROOT, SEEDS, label, parent

LIMIT = 768
BATCH = 12
OUT = ROOT / "extended"


def models():
    yield SOURCE, False
    for seed in SEEDS:
        yield f"loop_plain_{seed}", False
        yield parent(seed), False
        yield parent(seed), True
    for width in (5120, 6144, 4096, 7168):
        for seed in SEEDS:
            for method in ("context", "energy"):
                for suffix in ("_soft", "_keys"):
                    yield label(seed, width, method) + suffix, False


def tag(name, repeat):
    return name + ("_repeat" if repeat else "")


def extended_plan():
    from campaign import Work

    for name, repeat in models():
        key = tag(name, repeat)
        yield Work(
            "reason-" + key,
            OUT / key / "result.json",
            ("./torch-run", "extended_study.py", name, str(int(repeat))),
            (LAB / name / "export.json",),
        )


def gated(rows, limit):
    # Count the end token in the cap. No claim of separately timed shorter runs.
    return {
        r["uid"]: int(r["correct"] and r["done"] and r["length"] < limit) for r in rows
    }


def generate(engine, rows, budget):
    replies = engine.generate([(SYSTEM, r.prompt) for r in rows], budget)
    result = []
    for r, (pred, length, done) in zip(rows, replies, strict=True):
        result.append(
            {
                "uid": r.uid,
                "domain": r.domain,
                "done": done,
                "length": length,
                "pred": pred if done else "",
                "correct": done and pred.strip().casefold() == r.answer.casefold(),
            }
        )
    return result


def configure(engine):
    import torch

    if torch.cuda.get_per_process_memory_fraction() > 0.4:
        raise RuntimeError("Use guarded launcher")
    engine.thinking = True
    engine.guidance = "\n\n" + (path_for("student") / "SYSTEM_PROMPT.txt").read_text()
    engine.model.generation_config.cache_implementation = "static"
    engine.model.generation_config.disable_compile = True


def run(name, repeat):
    import torch

    if (name, repeat) not in models():
        raise ValueError("Unexpected model or layout")
    folder = OUT / tag(name, repeat)
    engine, identity = load_checked(name)
    configure(engine)
    questions = challenge()
    plan = json.loads((LAB / name / "layout.json").read_text()) if repeat else None
    start = plan["plan"]["start"] if repeat else None
    config = {
        "model": identity,
        "repeat": repeat,
        "start": start,
        "batch": BATCH,
        "limit": LIMIT,
        "digest": digest(questions),
    }
    path = folder / "progress.json"
    saved = (
        json.loads(path.read_text())
        if path.exists()
        else {"rows": [], "seconds": 0, **config}
    )
    if any(saved[k] != v for k, v in config.items()):
        raise RuntimeError("Progress provenance mismatch")
    rows = saved["rows"]
    if [r["uid"] for r in rows] != [q.uid for q in questions[: len(rows)]]:
        raise RuntimeError("Generation order changed")
    with layout(engine, start, "repeat") if repeat else nullcontext():
        for i in range(len(rows), len(questions), BATCH):
            t = time.monotonic()
            rows.extend(generate(engine, questions[i : i + BATCH], LIMIT))
            saved["seconds"] += time.monotonic() - t
            saved["peak"] = max(saved.get("peak", 0), torch.cuda.max_memory_allocated())
            write(path, saved)
            print(
                "scored",
                len(rows),
                "seconds",
                round(saved["seconds"], 1),
                "peak",
                saved["peak"],
                flush=True,
            )
    if scores(saved, questions) != gated(rows, LIMIT):
        raise RuntimeError("Incorrect completion budget")
    write(folder / "result.json", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("repeat", type=int, choices=(0, 1))
    a = p.parse_args()
    run(a.model, bool(a.repeat))
