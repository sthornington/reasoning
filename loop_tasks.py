"""Matched serial decisions with one unconstrained generated token per question."""

import json
import random
import statistics
import string
import time

from core_eval import SYSTEM
from inquiry import ROOT, write
from skills_probe import Case, digest
from teach_large import LargeTeacher
from teacher_report import paired_questions, scores

OUT = ROOT / "loop"
SOURCE = "iq_program_1917"
DESIGN = {
    "localize": (671943, 16, (2, 3, 4)),
    "recheck": (608332, 16, (2, 3, 4)),
    "route": (417602, 64, (1, 2, 3, 4, 6)),
    "map": (402813, 12, (1, 2, 3, 4)),
    "fit": (938705, 160, (1, 2, 3, 4)),
    "fresh": (290615, 64, (1, 2, 3, 4, 6)),
    "confirm": (126571, 64, (1, 2, 3, 4, 6)),
}


def puzzles(split):
    seed, count, distances = DESIGN["route" if split == "route_changed" else split]
    rng = random.Random(seed)
    result = []
    for distance in distances:
        for i in range(count):
            chain = list(string.ascii_uppercase[:16])
            rng.shuffle(chain)
            edges = list(zip(chain, chain[1:] + chain[:1], strict=True))
            rng.shuffle(edges)
            # The two paths cannot intersect. Both choices are equally many steps away
            # from their own starting points, and their order is independent of the query.
            starts = [0, rng.randrange(7, 10)]
            ends = [chain[j + distance] for j in starts]
            rng.shuffle(ends)
            table = ", ".join(f"{a}->{b}" for a, b in edges)
            for k, j in enumerate(starts):
                if split in ("confirm", "route_changed"):
                    prompt = (
                        f"Each arrow is one move. Map: {table}. After exactly {distance} "
                        f"moves from {chain[j]}, do you reach {ends[0]} or {ends[1]}? Reply with the destination letter alone."
                    )
                else:
                    prompt = (
                        f"Follow this map: {table}. Start at {chain[j]}. Take exactly {distance} "
                        f"step{'s' if distance != 1 else ''} along the arrows. Which station do you reach, {ends[0]} or {ends[1]}? Give only the station letter."
                    )
                domain = f"hop{distance}"
                result.append(
                    Case(
                        f"{split}-{domain}-{i}-{k}", domain, prompt, chain[j + distance]
                    )
                )
    return result


def one_token(engine, split, path, teacher=False, *, cuda_peak=True):
    questions = puzzles(split)
    if path.exists():
        scores(json.loads(path.read_text()), questions)
        return
    engine.generate([(SYSTEM, questions[0].prompt)], 1)
    # One pair per distance, from the same held-out tasks, independent of correctness.
    timings = []
    for j in range(0, len(questions), 128):
        for q in questions[j : j + 2]:
            tic = time.monotonic()
            engine.generate([(SYSTEM, q.prompt)], 1)
            timings.append(1000 * (time.monotonic() - tic))
    if not teacher and cuda_peak:
        import torch

        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    rows = []
    for j in range(0, len(questions), 32):
        part = questions[j : j + 32]
        replies = engine.generate([(SYSTEM, r.prompt) for r in part], 1)
        for r, (text, length, _) in zip(part, replies, strict=True):
            # At exactly one token reaching the limit is expected. No preselected vocabulary.
            if length > 1:
                raise RuntimeError("Over budget")
            rows.append(
                {
                    "uid": r.uid,
                    "domain": r.domain,
                    "pred": text,
                    "done": True,
                    "correct": text.strip().casefold() == r.answer.casefold(),
                }
            )
    data = {
        "digest": digest(questions),
        "rows": rows,
        "seconds": time.monotonic() - start,
        "single_ms": statistics.median(timings),
        "peak_gib": None
        if teacher or not cuda_peak
        else torch.cuda.max_memory_allocated() / 2**30,
        "budget": 1,
        "teacher": teacher,
    }
    pairs, parts = paired_questions(questions, scores(data, questions))
    print(
        path,
        round(data["seconds"], 2),
        {k: sum(pairs[i] for i in v) for k, v in parts.items()},
        flush=True,
    )
    write(path, data)


if __name__ == "__main__":
    teacher = LargeTeacher(memory_fraction=0.72)
    for split in ("fresh", "confirm"):
        one_token(teacher, split, OUT / "teacher" / f"{split}.json", teacher=True)
