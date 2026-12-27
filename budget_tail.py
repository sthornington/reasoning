"""Retry only unfinished generations, never using answer accuracy to choose what to retry."""

import argparse
import json

from challenge import challenge
from core_eval import SYSTEM
from host_snapshot import fingerprint
from infer import path_for
from inquiry import ROOT, write
from skills_probe import LAB, load_engine
from student_budget import TRIALS
from teacher_report import scores

LIMIT = 2048
BATCH = 12


def combine(original, retries):
    pending = {r["uid"] for r in original if not r["done"]}
    if set(retries) != pending:
        raise ValueError("Wrong retry population")
    return [retries[r["uid"]] if not r["done"] else r for r in original]


def run(name, once=False):
    import torch

    if torch.cuda.get_per_process_memory_fraction() > 0.4:
        raise RuntimeError("Run through the guarded torch-run launcher")
    data = ROOT / TRIALS[name]
    file = data / "retry.json"
    questions = challenge()
    original = json.loads((data / "pairs.json").read_text())
    scores(original, questions)
    if file.exists():
        scores(json.loads(file.read_text()), questions)
        return
    keyed = {q.uid: q for q in questions}
    queue = [keyed[r["uid"]] for r in original["rows"] if not r["done"]]
    engine = load_engine(name)
    identity = fingerprint(engine.model)
    if (
        name != "core"
        and identity != json.loads((LAB / name / "export.json").read_text())["digest"]
    ):
        raise ValueError("Model mismatch")
    if name == "core" and identity not in (ROOT / "core-budget.log").read_text():
        raise ValueError("Original core changed")
    engine.thinking = True
    engine.guidance = "\n\n" + (path_for("student") / "SYSTEM_PROMPT.txt").read_text()
    # Give each layer a fixed KV buffer instead of reallocating it at every step.
    engine.model.generation_config.cache_implementation = "static"
    engine.model.generation_config.disable_compile = True
    progress = data / "partial.json"
    meta = {
        "digest": original["digest"],
        "model": identity,
        "limit": LIMIT,
        "batch": BATCH,
    }
    retried = {}
    if progress.exists():
        saved = json.loads(progress.read_text())
        if saved["meta"] != meta:
            raise ValueError("Retry configuration changed")
        retried = saved["rows"]
        if set(retried) != {q.uid for q in queue[: len(retried)]}:
            raise ValueError("Retry order changed")
    left = queue[len(retried) :]
    print(name, len(queue), "previously unfinished", flush=True)
    for j in range(0, len(left), BATCH):
        batch = left[j : j + BATCH]
        replies = engine.generate([(SYSTEM, q.prompt) for q in batch], LIMIT)
        for q, (pred, length, done) in zip(batch, replies, strict=True):
            retried[q.uid] = {
                "uid": q.uid,
                "domain": q.domain,
                "done": done,
                "pred": pred if done else "",
                "length": length,
                "correct": done and pred.strip().casefold() == q.answer.casefold(),
            }
        write(progress, {"meta": meta, "rows": retried})
        print(
            "peak allocated / reserved GiB",
            torch.cuda.max_memory_allocated() / 2**30,
            torch.cuda.max_memory_reserved() / 2**30,
        )
        print(
            "attempted",
            len(retried),
            "finished",
            sum(r["done"] for r in retried.values()),
            "correct",
            sum(r["correct"] for r in retried.values()),
            flush=True,
        )
        if once and len(retried) < len(queue):
            return
    result = {
        "digest": original["digest"],
        "limit": LIMIT,
        "retried": len(queue),
        "model": identity,
        "rows": combine(original["rows"], retried),
    }
    scores(result, questions)
    write(file, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=TRIALS)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    run(args.model, args.once)
