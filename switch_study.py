"""Can a dense model infer the untested button from two observations?"""

import argparse
import random
from functools import lru_cache
from typing import NamedTuple

from cognition import GAME, OUT
from compact_transfer import model as compact
from extended_study import LIMIT
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import SEEDS, read

ROOT = OUT / "buttons"
MODES = {"direct": 24, "deliberating": LIMIT}
SPLITS = ("fit", "replicate", "test")
ARMS = {
    "long": "Deliberating answers",
    "random": "Random heads",
    "direct": "Direct answers",
    "key": "Answer keys",
    "weak": "Weak heads",
}
N = 24


class Trial(NamedTuple):
    uid: str
    prompt: str
    a: str
    b: str
    anchor: str
    observed: str
    gold: str


def source(seed):
    return compact(seed, "joint")


def edited(seed, arm):
    if seed not in SEEDS or arm not in ARMS:
        raise ValueError("Unknown button edit")
    return f"buttons_{seed}_{arm}"


@lru_cache(maxsize=3)
def panel(split):
    rng = random.Random(912508)
    seen = {"ABC", "DEF", "JKL", "MNO", "PQR", "STU", "VWX", "XYZ"}
    for part in SPLITS:
        items = []
        orders = list(range(4)) * (N // 4)
        rng.shuffle(orders)
        for i, order in enumerate(orders):
            while True:
                buttons = rng.sample("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 3)
                key = "".join(sorted(buttons))
                if key not in seen:
                    break
            seen.add(key)
            first, second, third = rng.sample("123", 3)
            k = rng.choice(buttons)
            a, b = sorted(set(buttons) - {k})
            known, hidden = (a, b) if order % 2 == 0 else (b, a)
            for j in range(6):
                v, u = (j // 2, j % 2) if j < 4 else (j - 4, 2)
                light = (first, second)[v]
                goal = (first, second, third)[u]
                facts = [(known, light), (k, third)]
                if order >= 2:
                    facts.reverse()
                if part == "test":
                    prompt = (
                        "Available buttons: " + " ".join(buttons) + ". Lamps: 1 2 3.\n"
                    )
                    prompt += "".join(
                        f"Trying {x} turned on lamp {y}.\n" for x, y in facts
                    )
                    prompt += f"Which single button lights lamp {goal}? Return just its letter."
                else:
                    prompt = "Buttons are " + " ".join(buttons) + ". Lamps are 1 2 3.\n"
                    prompt += "".join(f"Test {x} lit lamp {y}.\n" for x, y in facts)
                    prompt += (
                        f"Give just the letter of the button that lights lamp {goal}."
                    )
                gold = k if u == 2 else known if u == v else hidden
                items.append(Trial(f"{part}-{i}-{j}", prompt, a, b, k, known, gold))
        if part == split:
            return tuple(items)
    raise ValueError(split)


def protocol(split):
    return digest((GAME, MODES, panel(split)))


def path(name, split, mode):
    return ROOT / name / f"{split}-{mode}.json"


def check(data, fp, split, mode, partial=False):
    qs = panel(split)
    n = len(data["rows"])
    if (
        data["model"] != fp
        or data["protocol"] != protocol(split)
        or data["mode"] != mode
        or n > len(qs)
        or (not partial and n != len(qs))
    ):
        raise ValueError("Button panel mismatch")
    for q, r in zip(qs[:n], data["rows"], strict=True):
        if (
            r["uid"] != q.uid
            or not 0 <= r["tokens"] <= MODES[mode]
            or not isinstance(r["done"], bool)
            or (not r["done"] and r["answer"])
        ):
            raise ValueError("Invalid button response")
    return data["rows"]


def collect(engine, name, fp, split, mode):
    dest = path(name, split, mode)
    if dest.exists():
        return check(read(dest), fp, split, mode)
    if engine.thinking != (mode == "deliberating"):
        raise ValueError("Wrong response mode")
    pending = dest.with_suffix(".partial")
    state = (
        read(pending)
        if pending.exists()
        else {"protocol": protocol(split), "model": fp, "mode": mode, "rows": []}
    )
    rows = check(state, fp, split, mode, partial=True)
    qs = panel(split)
    for start in range(len(rows), len(qs), 24):
        part = qs[start : start + 24]
        outputs = engine.generate([(GAME, q.prompt) for q in part], MODES[mode])
        for q, (answer, tokens, done) in zip(part, outputs, strict=True):
            rows.append(
                {
                    "uid": q.uid,
                    "answer": answer.strip() if done else "",
                    "tokens": tokens,
                    "done": done,
                }
            )
        write(pending, state)
        print(name, split, mode, len(rows), flush=True)
    check(state, fp, split, mode)
    pending.replace(dest)
    return rows


def teacher(engine=None):
    from switch_sequence import run
    from teach_large import LargeTeacher

    if engine is None:
        engine = LargeTeacher(context=1536, memory_fraction=0.695)
    fp = path_for("teacher").name
    if engine.thinking:
        raise ValueError("Unexpected teacher mode")
    run(engine, "teacher", fp)
    try:
        for split in ("fit", "test"):
            for mode in MODES:
                engine.thinking = mode == "deliberating"
                collect(engine, "teacher", fp, split, mode)
    finally:
        engine.thinking = False
    write(ROOT / "teacher/complete.json", {"model": fp, "test": protocol("test")})


def student(name):
    from switch_edit import replay
    from switch_sequence import run

    engine, fp = load_checked(name)
    if name.startswith("buttons_"):
        replay(engine, name, fp)
    run(engine, name, fp)
    collect(engine, name, fp, "test", "direct")
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Button evaluation changed the student")
    write(ROOT / name / "complete.json", {"model": fp, "test": protocol("test")})


def jobs(seed):
    from campaign import Work
    from reasoning_guard import ROOT as GUARD

    base = source(seed)
    observations = GUARD / "teacher/direct.json"
    if seed == SEEDS[0]:
        yield Work(
            "buttons-teacher",
            ROOT / "teacher/complete.json",
            ("./vllm-run", "memory_watch.py", "switch_study.py", "teacher"),
            (observations,),
        )
    scan = ROOT / str(seed) / "scan.json"
    deps = (LAB / base / "export.json", *(path("teacher", "fit", k) for k in MODES))
    if seed != SEEDS[0]:
        deps += (ROOT / str(SEEDS[0]) / "scan.json",)
    yield Work(
        f"buttons-map-{seed}",
        scan,
        ("./torch-run", "switch_edit.py", str(seed), "map"),
        deps,
    )
    for arm in (None, *ARMS):
        name = base if arm is None else edited(seed, arm)
        marker = LAB / name / ("export.json" if arm is None else "buttons.json")
        if arm:
            yield Work(
                f"buttons-edit-{name}",
                marker,
                ("./torch-run", "switch_edit.py", str(seed), arm),
                (scan,),
            )
        yield Work(
            f"buttons-test-{name}",
            ROOT / name / "complete.json",
            ("./torch-run", "switch_study.py", name),
            (marker, observations),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "name",
        choices=[
            "teacher",
            *(
                n
                for seed in SEEDS
                for n in (source(seed), *(edited(seed, k) for k in ARMS))
            ),
        ],
    )
    a = p.parse_args()
    if a.name == "teacher":
        from measurement_order import jobs as presentations
        from measurement_order import run as presentation
        from teach_large import LargeTeacher

        loaded = LargeTeacher(context=1536, memory_fraction=0.695)
        follow = next(presentations())
        if not follow.marker.exists() and all(f.is_file() for f in follow.requires):
            presentation("teacher", loaded)
        teacher(loaded)
    else:
        student(a.name)
