"""Frozen contrast between accepting one booking and accepting both."""

import argparse
import random
from functools import lru_cache
from itertools import product

from binding import ROOT, groups, models
from core_eval import SYSTEM
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from operands import BUDGET, key, panels
from route_transfer import load_checked
from skills_probe import Case, digest
from subtraction import inputs
from teacher_report import scores
from width_study import SEEDS, read

OUT = ROOT / "joint"
COUNT = 48
GRID = tuple(product(range(2), range(2), range(3)))


@lru_cache(maxsize=1)
def design():
    used = {key(*q) for rows in panels().values() for pair in rows for q in pair}
    for rows in inputs().values():
        for t, a, b, d in rows:
            used.update((key(t, a, b), key(t, a, b + d)))
    for rows in groups().values():
        used.update(key(t, *amounts) for _, t, amounts in rows)
    rng = random.Random(917502)
    result = []
    for i in range(COUNT):
        axis, step = i % 2, (1, 10)[i // 2 % 2]
        while True:
            pair = tuple(rng.sample(range(11, 36), 2))
            total = rng.randint(66, 99)
            alt = tuple(v + step * (j == axis) for j, v in enumerate(pair))
            keys = {key(total, *pair), key(total, *alt)}
            if (
                len(keys) == 2
                and not used.intersection(keys)
                and total - sum(alt) >= 10
                and all(abs(a - b) >= 5 for a, b in (pair, alt))
            ):
                used.update(keys)
                break
        teams = tuple(
            rng.sample(
                ["Red", "Blue", "Green", "Gold", "Silver", "White", "Black", "Yellow"],
                2,
            )
        )
        result.append((total, teams, pair, alt))
    return tuple(result)


def questions():
    out = []
    for i, (total, teams, base, changed) in enumerate(design()):
        for order, version, role in GRID:
            amounts = (base, changed)[version]
            x, y = order, 1 - order
            accept = f"only the {teams[role]} team" if role < 2 else "both teams"
            prompt = (
                f"A ferry has {total} empty seats. The {teams[x]} team requests {amounts[x]} seats. "
                f"The {teams[y]} team requests {amounts[y]} seats. The captain approves the booking for {accept}. "
                "How many seats remain empty? Give only the integer."
            )
            answer = total - (amounts[role] if role < 2 else sum(amounts))
            kind = "both" if role == 2 else ("first" if role == order else "second")
            out.append(
                Case(f"joint-{i}-{order}{version}{role}", kind, prompt, str(answer))
            )
    return out


def metrics(data):
    qs = questions()
    hits = scores(data, qs)
    out = {k: {} for k in ("first", "second", "single", "both", "all")}
    for i in range(COUNT):
        cases = qs[i * len(GRID) : (i + 1) * len(GRID)]
        for role, by_family in out.items():
            subset = [
                q
                for q in cases
                if role == "all"
                or q.domain == role
                or (role == "single" and q.domain != "both")
            ]
            by_family[i] = int(all(hits[q.uid] for q in subset))
    return out


def metadata(identity):
    return {"model": identity, "study": digest((SYSTEM, BUDGET, questions()))}


def run(name, engine=None):
    from width_eval import evaluate_exact

    if name == "teacher":
        if engine is None:
            from teach_large import LargeTeacher

            engine = LargeTeacher(memory_fraction=0.695)
        if engine.thinking:
            raise ValueError("Expected direct teacher")
        identity = path_for(name).name
    else:
        engine, identity = load_checked(name)
    folder = OUT / name
    meta = metadata(identity)
    old = folder / "model.json"
    if old.exists() and read(old) != meta:
        raise ValueError("Different ferry setup")
    write(old, meta)
    evaluate_exact(engine, questions(), folder / "answers.json")
    stats = metrics(read(folder / "answers.json"))
    if name != "teacher" and fingerprint(engine.model) != identity:
        raise RuntimeError("Evaluation mutated weights")
    print(name, {k: sum(v.values()) for k, v in stats.items()}, flush=True)
    write(folder / "complete.json", meta)


def jobs(seed):
    from campaign import Work

    if seed == SEEDS[0]:
        from operand_controls import OUT as controls

        yield Work(
            "joint-teacher",
            OUT / "teacher/complete.json",
            ("./vllm-run", "memory_watch.py", "binding_joint.py", "teacher"),
            (controls / "teacher/complete.json",),
        )
    for name, _ in models(seed):
        yield Work(
            "joint-" + name,
            OUT / name / "complete.json",
            ("./torch-run", "binding_joint.py", name),
            (ROOT / name / "complete.json",),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "name",
        choices=["teacher", *(name for seed in SEEDS for name, _ in models(seed))],
    )
    run(p.parse_args().name)
