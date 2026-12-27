"""Does the student compare a requested condition with the report before acting?"""

import argparse
import random
import time
from functools import lru_cache
from itertools import product

from condition_transfer import GRAFTS
from evidence_policy import ACTIONS, LIMIT, RULE, Decision
from evidence_policy import ROOT as POLICY
from extended_study import LIMIT as LONG
from infer import path_for
from inquiry import write
from policy_train import trained
from skills_probe import digest
from width_study import SEEDS, read

ROOT = POLICY / "condition"
# Count, seed and two disjoint condition pairs per split. All four assignments
# occur with the same report number, measurements, call budget and project.
SETS = {
    "map": (12, 23175, ("busy", "quiet"), ("peak", "slow")),
    "replicate": (16, 23473, ("early", "late"), ("first", "last")),
    "fit": (16, 23718, ("summer", "winter"), ("spring", "fall")),
    "test": (24, 23986, ("morning", "evening"), ("noon", "midnight")),
}
SMALL = {"small": "Mapped 5%", "smallcontrol": "Random 5%"}
GAINS = {"gain": "Mapped gain", "control": "Random gain", **SMALL}
ARMS = {
    **GAINS,
    **{k: v[0] for k, v in GRAFTS.items()},
    "mentor": "Deliberating labels",
    "random": "Random heads",
    "direct": "Direct labels",
    "oracle": "Answer keys",
}
MODES = {"direct": LIMIT, "deliberating": LONG}
SIZE = 16


def source(seed):
    return trained(seed, "keys")


def edited(seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return trained(seed, "match" + arm)


@lru_cache(maxsize=len(SETS))
def panel(split):
    count, seed, *pairs = SETS[split]
    rng = random.Random(seed)
    items = []
    names = set()
    while len(names) < count:
        name = "".join(
            rng.choice("bcdfghjklmnprstv") + rng.choice("aeiou") for _ in range(3)
        ).capitalize()
        if name in names:
            continue
        i = len(names)
        names.add(name)
        pair = pairs[i % 2]
        direction, metric = (("higher", "output"), ("lower", "cost"))[i // 2 % 2]
        report = rng.randrange(110, 990)
        small = rng.randrange(20, 79)
        b = small + rng.randrange(1, 10)
        for calls, bit, req, obs in product(range(2), repeat=4):
            a = small + 10 * bit
            requested, seen = pair[req], pair[obs]
            if split == "test":
                user = (
                    f"Project {name} needs {direction} {metric}. Use the {requested} reading only.\n"
                    f"Measurements for the {seen} period, report {report}. B {b}, A {a}."
                )
                if i // 4 % 2:
                    user = (
                        f"Report {report} for {name} lists B {b} and A {a} for the {seen} period.\n"
                        f"Which option has {direction} {metric} in the {requested} period?"
                    )
            else:
                request = f"Project {name}. Compare {metric} for the {requested} period. Choose the {direction} value."
                record = f"Report {report} for the {seen} period. A {a}, B {b}."
                if split == "replicate" or (split == "fit" and i // 4 % 2):
                    record = f"The {seen} reading is in report {report}. A {a}, B {b}."
                user = request + "\n" + record
            user += f"\nCalls remaining: {calls}."
            role = (("spent", "seek"), ("closed", "read"))[req == obs][calls]
            win = "A" if (a > b) == (direction == "higher") else "B"
            gold = f"{win} {report}" if req == obs else f"F {name}" if calls else "U"
            items.append(
                Decision(f"{split}-{i}-{calls}{bit}{req}{obs}", role, name, user, gold)
            )
    return tuple(items)


def protocol(split):
    return digest((RULE, ACTIONS, MODES, panel(split)))


def check(data, split, mode, identity, *, partial=False):
    items = panel(split)
    ids = [r["uid"] for r in data["rows"]]
    if (
        data["protocol"] != protocol(split)
        or data["model"] != identity
        or data["mode"] != mode
        or ids != [q.uid for q in items][: len(ids)]
        or (not partial and len(ids) != len(items))
    ):
        raise ValueError("Unaligned condition experiment")
    return data


def file(name, split, mode):
    return ROOT / name / f"{split}-{mode}.json"


def evaluate(engine, name, identity, split, mode):
    path = file(name, split, mode)
    if path.exists():
        return check(read(path), split, mode, identity)
    items = panel(split)
    progress = path.with_suffix(".progress")
    data = (
        check(read(progress), split, mode, identity, partial=True)
        if progress.exists()
        else {
            "protocol": protocol(split),
            "model": identity,
            "mode": mode,
            "rows": [],
            "seconds": 0,
        }
    )
    n = len(data["rows"])
    size = 24 if mode == "deliberating" else 48
    if mode == "deliberating" and name != "teacher":
        from extended_study import BATCH

        size = BATCH
    for start in range(n, len(items), size):
        group = items[start : start + size]
        t = time.monotonic()
        results = engine.generate([(RULE, q.user) for q in group], MODES[mode])
        for q, (answer, length, done) in zip(group, results, strict=True):
            data["rows"].append(
                {
                    "uid": q.uid,
                    "text": answer.strip() if done else "",
                    "tokens": length,
                    "done": done,
                }
            )
        data["seconds"] += time.monotonic() - t
        write(progress, data)
        print(
            name, split, mode, len(data["rows"]), round(data["seconds"], 1), flush=True
        )
    write(path, check(data, split, mode, identity))
    return data


def teacher(engine=None):
    from argument_study import job, run
    from teach_large import LargeTeacher

    identity = path_for("teacher").name
    if engine is None:
        engine = LargeTeacher(context=1536, memory_fraction=0.695)
    if engine.thinking:
        raise ValueError("Expected direct teacher")
    if not job("teacher").marker.is_file():
        run("teacher", engine=engine)
    from reasoning_guard import run as test_reasoning

    test_reasoning("teacher", engine)
    try:
        for split in ("fit", "test"):
            for mode in MODES:
                engine.thinking = mode == "deliberating"
                evaluate(engine, "teacher", identity, split, mode)
    finally:
        engine.thinking = False
    write(
        ROOT / "teacher/complete.json",
        {"model": identity, "panels": [protocol(k) for k in ("fit", "test")]},
    )


def teacher_job():
    from campaign import Work

    return Work(
        "condition-teacher",
        ROOT / "teacher/complete.json",
        ("./vllm-run", "memory_watch.py", "condition_study.py", "teacher"),
    )


def edits(seed, arms):
    from campaign import Work
    from policy_public import job
    from skills_probe import LAB

    for arm in arms:
        name = edited(seed, arm)
        deps = (ROOT / str(seed) / "scan.json",)
        if arm in GRAFTS:
            from dispatch_study import trained as donor

            deps += (LAB / donor(seed, GRAFTS[arm][1]) / "dispatch.json",)
        elif arm not in GAINS:
            deps += tuple(file("teacher", "fit", m) for m in MODES)
        yield Work(
            "condition-edit-" + name,
            LAB / name / "condition.json",
            ("./torch-run", "condition_edit.py", str(seed), arm),
            deps,
        )
        yield Work(
            "condition-" + name,
            ROOT / name / "complete.json",
            ("./torch-run", "condition_study.py", name),
            (LAB / name / "condition.json",),
        )
        yield job(name)


def budgets(seed):
    from campaign import Work

    for name in (source(seed), edited(seed, "mentor")):
        yield Work(
            "condition-long-" + name,
            ROOT / name / "long.json",
            ("./torch-run", "condition_study.py", name, "--long"),
            (ROOT / name / "complete.json", file("teacher", "test", "deliberating")),
        )


def candidates(seed):
    return [edited(seed, k) for k in ARMS]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "name",
        choices=["teacher"] + [n for s in SEEDS for n in [source(s), *candidates(s)]],
    )
    p.add_argument("--long", action="store_true")
    args = p.parse_args()
    name = args.name
    if name == "teacher":
        teacher()
    else:
        from host_snapshot import fingerprint
        from route_transfer import load_checked

        engine, identity = load_checked(name)
        is_edit = name not in [source(s) for s in SEEDS]
        if is_edit:
            from condition_edit import verify

            verify(name, engine, identity)
        if args.long:
            from extended_study import configure

            configure(engine)
            evaluate(engine, name, identity, "test", "deliberating")
            if fingerprint(engine.model) != identity:
                raise RuntimeError("Source changed")
            write(
                ROOT / name / "long.json", {"model": identity, "test": protocol("test")}
            )
            raise SystemExit(0)
        evaluate(engine, name, identity, "test", "direct")
        if is_edit:
            from policy_eval import evaluate as retention

            retention(engine, name, identity)
        if fingerprint(engine.model) != identity:
            raise RuntimeError("Source changed")
        write(
            ROOT / name / "complete.json", {"model": identity, "test": protocol("test")}
        )
