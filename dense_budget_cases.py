"""Freeze independent calculation pairs and the matched layer-two control."""

from pathlib import Path

import dense_budget_plan as plan
import state_lessons as lesson
from binding_portable import checksum
from skills_probe import digest
from width_study import read

g = plan.g
tr, c = g.tr, g.c
ROOT = plan.ROOT / "paired"
INPUTS = ROOT / "panel.json"
SEEDS = (1912201, 1912229, 1912241)
LEVELS = (4, 6)
N = 576
LAYER, FOCUS = 2, 14
FULL, SINGLE, ALT, PART, LAST, OTHER, ALL, MATCH, RESTORE = ARMS = (
    "wide",
    "single",
    "alternate",
    "partial",
    "last",
    "other",
    "all",
    "matched",
    "restore",
)


def pairs():
    old = {q[0] for rows, _ in lesson.lessons() for q in rows}
    old.update(
        q[0] for flag in (False, True) for pair in lesson.probe(flag) for q in pair
    )
    old.update(q.prompt for q in lesson.live.fresh())
    seen = set()
    for seed in SEEDS:
        for level in LEVELS:
            qs = lesson.cases(seed + level, level)
            if len(qs) != 128:
                raise ValueError("Wrong family")
            for i, pair in enumerate(qs):
                if i % 32 >= 12:
                    continue
                p = {row[0] for row in pair}
                if len(p) != 2 or p & old or p & seen or pair[0][-1] == pair[1][-1]:
                    raise ValueError("Repeated prompt or unchanged answer")
                seen.update(p)
                yield seed, level, lesson.KINDS[i // 32], pair
    if len(seen) != N:
        raise ValueError("Missing prompts")


def conditions():
    metrics = plan.metrics(LAYER, False)
    ranks = plan.sweep(metrics)
    kept = set(ranks[21][2])
    if kept - {FOCUS} != set(ranks[20][2]) or len(kept) != 21:
        raise ValueError("Selection changed")
    gram = metrics[5]
    alt = min((abs(gram[j][j] - gram[FOCUS][FOCUS]), j) for j in kept - {FOCUS})[1]
    removed = set(range(plan.SIZE)) - kept
    return {
        FULL: ([], -1),
        SINGLE: ([FOCUS], -1),
        ALT: ([alt], -1),
        PART: (sorted(removed), -1),
        LAST: (sorted(removed), FOCUS),
        OTHER: (sorted(removed), alt),
        ALL: (sorted(removed | {FOCUS}), -1),
        MATCH: (sorted(removed | {alt}), -1),
        RESTORE: ([], -1),
    }


def config():
    return {
        "driver": checksum(Path(__file__)),
        "lessons": checksum(Path(lesson.__file__)),
        "parent": read(plan.DONE)["digest"],
        "prompts": digest(list(pairs())),
        "calibration": tr.a.c.d.PIN,
        "masks": digest(conditions()),
    }


def checked(file=None):
    rows = c.load(file or INPUTS, config())
    if (
        len(rows) != N
        or len({tuple(q) for q, _ in rows}) != N
        or set(map(tuple, tr.a.c.d.inputs())) & {tuple(q) for q, _ in rows}
    ):
        raise ValueError("Repeated input")
    for q, token in rows:
        if (
            not 4 < len(q) <= 512
            or q[0] != 1
            or any(type(v) is not int or not 0 <= v < 131072 for v in [*q, token])
        ):
            raise ValueError("Invalid history")
    return rows


def prepare():
    if INPUTS.is_file():
        return checked()
    from transformers import AutoTokenizer

    live = tr.a.c.d.prior.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    rows = [q for _, _, _, pair in pairs() for q in pair]
    samples = []
    for prefix, work, _ in lesson.encode(tok, rows):
        j = len(work) // 2
        samples.append([prefix + work[:j], work[j]])
    ROOT.mkdir(exist_ok=True, parents=True)
    c.save(INPUTS, config(), samples, checked)
    print(
        "Verified",
        len(samples),
        "histories, longest",
        max(len(x) for x, _ in samples),
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "budget-independent-cases",
        INPUTS,
        ("./run-block-cut", "--budget-cases"),
        (plan.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
