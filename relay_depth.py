"""Test length generalization on identical six-table contexts at three depths."""

import argparse
import random
from string import ascii_uppercase

from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from relay_study import MODES, ROOT, Trial, candidates, collect, protocol
from route_transfer import load_checked
from width_study import SEEDS

LEVELS = (2, 4, 6)
COUNT = 24
SPLIT = "distance"
STUDY = {
    SPLIT: (521958, COUNT, LEVELS),
    "depth_map": (301634, 12, LEVELS),
    "depth_rep": (921108, 16, LEVELS),
    "depth_projection": (853231, 16, LEVELS),
    "depth_fit": (738214, 32, LEVELS),
    "depth_final": (962351, 24, (2, 4, 5, 6)),
    "depth_rollback_map": (7390661, 12, (2, 4, 5, 6)),
    "depth_rollback_rep": (7390662, 16, (2, 4, 5, 6)),
    "depth_rollback_test": (7390663, 32, (2, 4, 5, 6)),
    "depth_suffix": (6018163, 24, (5, 6)),
}


def generate(split=SPLIT):
    yield from sequences(split, *STUDY[split])


def sequences(split, seed, count, levels):
    rng = random.Random(seed)
    for i in range(count):
        letters = rng.sample(ascii_uppercase, 21)
        groups = [letters[j : j + 3] for j in range(0, 21, 3)]
        lines = []
        routes = {k: [k] for k in groups[0]}
        for n in range(1, 7):
            a, b = groups[n - 1 : n + 1]
            table = dict(zip(a, rng.sample(b, 3), strict=True))
            for chain in routes.values():
                chain.append(table[chain[-1]])
            lines.append(
                f"Step {n}: "
                + ", ".join(f"{k} -> {table[k]}" for k in rng.sample(a, 3))
                + "."
            )
        tables = "\n".join(lines)
        for depth in levels:
            for j, chain in enumerate(routes.values()):
                prompt = (
                    tables
                    + f"\nStart at {chain[0]}. Follow the first {depth} steps in order. Give only the letter reached."
                )
                if split == "depth_final" or split.startswith("depth_rollback_"):
                    prompt = (
                        tables
                        + f"\nBegin on {chain[0]}. Where are you immediately after step {depth}? Return that single letter."
                    )
                yield Trial(
                    ("" if split == SPLIT else split + "-") + f"{i}-{depth}-{j}",
                    prompt,
                    tables,
                    chain[1],
                    chain[depth],
                    "".join(sorted(groups[depth])),
                )


def done(name):
    return ROOT / name / "depth.json"


def run(name, engine=None):
    if name == "teacher":
        from teach_large import LargeTeacher

        if engine is None:
            engine = LargeTeacher(context=1536, memory_fraction=0.695)
        fp = path_for("teacher").name
    else:
        if engine is not None:
            raise ValueError("Only reuse teacher")
        engine, fp = load_checked(name)
    try:
        splits = (SPLIT, "depth_fit", "depth_final") if name == "teacher" else (SPLIT,)
        for split in splits:
            for mode in MODES if name == "teacher" else ("direct",):
                engine.thinking = mode == "deliberating"
                collect(engine, name, fp, split, mode)
    finally:
        engine.thinking = False
    if name != "teacher" and fingerprint(engine.model) != fp:
        raise RuntimeError("Student changed on depth panel")
    write(done(name), {"model": fp, "protocol": protocol(SPLIT)})


def jobs(seed):
    from campaign import Work

    for name in candidates(seed):
        yield Work(
            "relay-depth-" + name,
            done(name),
            ("./torch-run", "relay_depth.py", name),
            (ROOT / name / "complete.json",),
        )
    if seed == SEEDS[0]:
        yield Work(
            "relay-depth-teacher",
            done("teacher"),
            ("./vllm-run", "memory_watch.py", "relay_depth.py", "teacher"),
            (ROOT / "teacher/complete.json",),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "name", choices=["teacher", *(n for seed in SEEDS for n in candidates(seed))]
    )
    run(p.parse_args().name)
