"""Distill composition of unfamiliar permutations with matched intermediate states."""

import argparse
import random
from functools import lru_cache
from string import ascii_uppercase
from typing import NamedTuple

from cognition import DIRECT, OUT
from compact_transfer import model
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from switch_study import MODES
from width_study import SEEDS, read

ROOT = OUT / "relay"
DESIGN = {
    "map": (828044, 12),
    "replicate": (146258, 16),
    "fit": (233891, 48),
    "test": (817368, 24),
    "longer": (414997, 16),
}
TESTS = ("test", "longer")
ARMS = {
    "cross": "Deliberating, exchange",
    "plain": "Deliberating, ordinary",
    "sham": "Deliberating, same box",
    "quick": "Direct, exchange",
    "weak": "Deliberating, weak site",
    "key": "Key, exchange",
    "keyplain": "Key, ordinary",
}


class Trial(NamedTuple):
    uid: str
    prompt: str
    prefix: str
    box: str
    gold: str
    options: str


def source(seed):
    return model(seed, "joint")


def edited(seed, arm):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("Unknown relay edit")
    return f"relay_{seed}_{arm}"


def candidates(seed):
    return {
        source(seed): "Starting model",
        **{edited(seed, k): v for k, v in ARMS.items()},
    }


def table(rng, keys, values, arrow):
    mapping = dict(zip(keys, rng.sample(values, 4), strict=True))
    shown = ", ".join(x + arrow + mapping[x] for x in rng.sample(keys, 4))
    return mapping, shown


@lru_cache(maxsize=len(DESIGN))
def panel(split):
    """Within a family the three low bits vary input alphabet, box and output map."""
    if split == "equivalent_changes":
        from matched_positions import cases

        return cases()
    if split == "moving_change":
        from moving_revision import cases

        return cases()
    if split == "changed_fourth":
        from route_revision import fresh

        return fresh()
    if split == "suffix_change":
        from route_suffix import trials

        return trials()
    if split == "distance" or split.startswith("depth_"):
        from relay_depth import generate

        return tuple(generate(split))
    seed, count = DESIGN[split]
    rng = random.Random(seed)
    trials = []
    for i in range(count):
        letters = rng.sample(ascii_uppercase, 24)
        groups = [letters[j : j + 4] for j in range(0, 24, 4)]
        boxes = groups[2]
        chosen = rng.sample(boxes, 2)
        inlet = [
            table(rng, group, boxes, " to " if split == "test" else " -> ")
            for group in groups[:2]
        ]
        outlets = []
        for group in groups[3:5]:
            if split == "longer":
                a, left = table(rng, boxes, groups[5], " -> ")
                b, right = table(rng, groups[5], group, " -> ")
                result = {x: b[a[x]] for x in boxes}
                suffix = f"Box to depot: {left}.\nDepot to gate: {right}.\nGive the final gate letter only."
            elif split == "test":
                result, text = table(rng, boxes, group, " to ")
                suffix = f"From locker to exit: {text}.\nWhich exit does the parcel reach? Reply with its letter alone."
            else:
                result, text = table(rng, boxes, group, " -> ")
                suffix = f"Box to gate: {text}.\nGive the final gate letter only."
            outlets.append((result, suffix, "".join(sorted(group))))
        for j in range(8):
            first, left = inlet[j >> 2]
            box = chosen[(j >> 1) & 1]
            start = next(key for key in first if first[key] == box)
            if split == "test":
                prefix = f"From entrance to locker: {left}.\nA parcel enters at {start}. Find its locker."
            else:
                prefix = (
                    f"Station to box: {left}.\nStart at station {start}. Find the box."
                )
            result, suffix, options = outlets[j & 1]
            trials.append(
                Trial(
                    f"{split}-{i}-{j}",
                    prefix + "\n" + suffix,
                    prefix,
                    box,
                    result[box],
                    options,
                )
            )
    if len({q.prompt for q in trials}) != len(trials):
        raise ValueError("Duplicate relay prompts")
    return tuple(trials)


def protocol(split):
    return digest((DIRECT, MODES, panel(split)))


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
        raise ValueError("Relay panel mismatch")
    for q, r in zip(qs[:n], data["rows"], strict=True):
        if (
            q.uid != r["uid"]
            or not isinstance(r["done"], bool)
            or not 0 <= r["tokens"] <= MODES[mode]
            or not isinstance(r["answer"], str)
            or (not r["done"] and r["answer"])
        ):
            raise ValueError("Invalid relay answer")
    return data["rows"]


def collect(engine, name, fp, split, mode):
    dest = path(name, split, mode)
    if dest.is_file():
        return check(read(dest), fp, split, mode)
    if engine.thinking != (mode == "deliberating"):
        raise ValueError("Wrong relay mode")
    pending = dest.with_suffix(".partial")
    state = (
        read(pending)
        if pending.exists()
        else {"model": fp, "mode": mode, "protocol": protocol(split), "rows": []}
    )
    rows = check(state, fp, split, mode, partial=True)
    qs = panel(split)
    for start in range(len(rows), len(qs), 24):
        block = qs[start : start + 24]
        answers = engine.generate([(DIRECT, q.prompt) for q in block], MODES[mode])
        for q, (answer, n, done) in zip(block, answers, strict=True):
            rows.append(
                {
                    "uid": q.uid,
                    "answer": answer.strip() if done else "",
                    "tokens": n,
                    "done": done,
                }
            )
        write(pending, state)
        print("Relay", name, split, mode, len(rows), flush=True)
    check(state, fp, split, mode)
    pending.replace(dest)
    return rows


def teacher(engine=None):
    from relay_depth import run as depth
    from teach_large import LargeTeacher

    if engine is None:
        engine = LargeTeacher(context=1536, memory_fraction=0.695)
    fp = path_for("teacher").name
    try:
        for split in ("fit", *TESTS):
            for mode in MODES:
                engine.thinking = mode == "deliberating"
                collect(engine, "teacher", fp, split, mode)
    finally:
        engine.thinking = False
    depth("teacher", engine)
    write(
        ROOT / "teacher/complete.json",
        {"model": fp, "splits": list(map(protocol, ("fit", *TESTS)))},
    )


def student(seed, arm):
    from relay_edit import replay

    name = source(seed) if arm == "base" else edited(seed, arm)
    engine, fp = load_checked(name)
    replay(engine, seed, arm, fp)
    for split in TESTS:
        collect(engine, name, fp, split, "direct")
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Changed relay student")
    write(
        ROOT / name / "complete.json",
        {"model": fp, "splits": list(map(protocol, TESTS))},
    )


def mapping_jobs(seed):
    from campaign import Work
    from relay_edit import scanfile

    base = source(seed)
    deps = (LAB / base / "compact.json",)
    if seed != SEEDS[0]:
        deps += (scanfile(SEEDS[0]),)
    yield Work(
        f"relay-map-{seed}",
        scanfile(seed),
        ("./torch-run", "relay_edit.py", str(seed), "map"),
        deps,
    )
    yield Work(
        f"relay-base-{seed}",
        ROOT / base / "complete.json",
        ("./torch-run", "relay_study.py", "base", "--seed", str(seed)),
        (scanfile(seed),),
    )


def training_jobs(seed, *, keys):
    from campaign import Work
    from relay_edit import scanfile

    required = (scanfile(seed), ROOT / source(seed) / "complete.json")
    if not keys:
        if seed == SEEDS[0]:
            yield Work(
                "relay-teacher",
                ROOT / "teacher/complete.json",
                ("./vllm-run", "memory_watch.py", "relay_study.py", "teacher"),
                required,
            )
        required += (ROOT / "teacher/complete.json",)
    for arm in ARMS:
        if arm.startswith("key") != keys:
            continue
        name = edited(seed, arm)
        saved = LAB / name / "relay.json"
        yield Work(
            "train-" + name,
            saved,
            ("./torch-run", "relay_edit.py", str(seed), arm),
            required,
        )
        yield Work(
            "reload-" + name,
            ROOT / name / "complete.json",
            ("./torch-run", "relay_study.py", arm, "--seed", str(seed)),
            (saved,),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=["teacher", "base", *ARMS])
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    a = p.parse_args()
    if a.arm == "teacher":
        teacher()
    else:
        student(a.seed, a.arm)
