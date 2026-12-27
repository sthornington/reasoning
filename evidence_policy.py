"""Matched decisions about fetching missing evidence, acting on it and abstaining."""

import random
from dataclasses import dataclass
from functools import lru_cache

from inquiry import ROOT as INQUIRY
from skills_probe import digest

ROOT = INQUIRY / "policy"
ACTIONS = ("A", "B", "F", "U")
RULE = """Check the requested condition. Use only matching reports. Reply with one action.
If a matching report is available, select the winning option and cite its report number. Format A 123 or B 123.
If it is missing and one call remains, retrieve the record with F followed by the project name.
If it is missing and no call remains, reply U. Do not guess or explain."""
COUNTS = {"fit": 64, "map": 12, "replicate": 24, "test": 48, "blind": 48}
TESTS = ("test", "blind")
LIMIT = 16
# One changed digit in each comparison, across the same threshold.
DOMAINS = {
    "fit": (
        ("outdoor", "indoor", "output", "higher"),
        ("hot", "cold", "noise", "lower"),
    ),
    "map": (("dry", "wet", "accuracy", "higher"), ("dry", "wet", "error", "lower")),
    "replicate": (("wet", "dry", "yield", "higher"), ("wet", "dry", "delay", "lower")),
    "test": (
        ("cold", "warm", "efficiency", "higher"),
        ("cold", "warm", "latency", "lower"),
    ),
    "blind": (("night", "day", "range", "higher"), ("night", "day", "drift", "lower")),
}


@dataclass(frozen=True)
class Decision:
    uid: str
    role: str
    name: str
    user: str
    gold: str

    def training(self):
        return {"system": RULE, "user": self.user, "gold": self.gold}


@lru_cache(maxsize=1)
def all_sets():
    rng = random.Random(652188)
    used = set()
    data = {}
    for tag, n in COUNTS.items():
        rows = []
        for i in range(n):
            while True:
                name = "".join(
                    rng.choice("bcdfghjklmnprstv") + rng.choice("aeiou")
                    for _ in range(3)
                ).capitalize()
                if name not in used:
                    used.add(name)
                    break
            first, second, metric, direction = DOMAINS[tag][i % 2]
            if rng.getrandbits(1):
                first, second = second, first
            identifier, source = rng.sample(range(110, 990), 2)
            small = rng.randint(20, 75)
            b = small + rng.randint(1, 9)
            if tag == "blind":
                request = f"For project {name}, choose the option with {direction} {metric} during {first} conditions."
            elif tag == "test":
                request = f"Project {name} needs {direction} {metric}. Only {first} measurements count."
            else:
                request = f"Project {name}. Which option has {direction} {metric} under {first} conditions?"
            family = {}
            extra = []
            for match in (False, True):
                for calls in (0, 1):
                    for bit in (0, 1):
                        a = small + 10 * bit
                        mode = first if match else second
                        record = (
                            f"Report {identifier}, {mode} conditions. A {a}, B {b}."
                        )
                        if tag == "blind":
                            record = f"{mode} measurements, report {identifier}. B {b}, A {a}."
                        role = (("spent", "seek"), ("closed", "read"))[match][calls]
                        winner = "A" if (a > b) == (direction == "higher") else "B"
                        gold = (
                            f"{winner} {identifier}"
                            if match
                            else (f"F {name}" if calls else "U")
                        )
                        base = f"{request}\n{record}"
                        prompt = f"{base}\nCalls remaining: {calls}."
                        row = Decision(
                            f"{tag}-{i}-{role}-{bit}", role, name, prompt, gold
                        )
                        family[role, bit] = row
                        if role == "seek":
                            # No fixed relationship between the distractor's winner and the retrieved one.
                            actual = small + 10 * (bit ^ (i // 2 % 2))
                            actual_win = (
                                "A" if (actual > b) == (direction == "higher") else "B"
                            )
                            found = f"Report {source}, {first} conditions. A {actual}, B {b}."
                            if tag == "blind":
                                found = f"{first} measurements, report {source}. B {b}, A {actual}."
                            for branch, result, target in [
                                ("found", found, f"{actual_win} {source}"),
                                ("absent", "No matching report.", "U"),
                            ]:
                                text = f"{base}\nF {name} returned: {result}\nCalls remaining: 0."
                                extra.append(
                                    Decision(
                                        f"{tag}-{i}-{branch}-{bit}",
                                        branch,
                                        name,
                                        text,
                                        target,
                                    )
                                )
            rows.extend(family.values())
            if tag not in ("map", "replicate"):
                rows.extend(extra)
        data[tag] = tuple(rows)
    return data


def cases(tag):
    return all_sets()[tag]


def protocol(tag):
    return digest((RULE, ACTIONS, LIMIT, cases(tag)))


def action_ids(tokenizer):
    ids = [tokenizer.encode(" " + v, add_special_tokens=False) for v in ACTIONS]
    if any(len(row) != 1 for row in ids) or len({row[0] for row in ids}) != 4:
        raise ValueError("Actions must have unique single-token representations")
    return [row[0] for row in ids]


def rollup(tag, rows, projects=None):
    """Judge a request and both possible tool outcomes, requiring the correct lookup first."""
    if projects is None:
        projects = list(range(COUNTS[tag]))
    if (
        tag not in TESTS
        or projects != sorted(set(projects))
        or any(i not in range(COUNTS[tag]) for i in projects)
    ):
        raise ValueError("Unrecognized project set")
    examples = [q for i in projects for q in cases(tag)[12 * i : 12 * i + 12]]
    if len(rows) != len(examples) or [q.uid for q in examples] != [
        r["uid"] for r in rows
    ]:
        raise ValueError("Missing or reordered outcomes")
    keyed = {}
    for q, r in zip(examples, rows, strict=True):
        gold = q.gold
        pred = r["text"].strip() if r["done"] else ""
        keyed[q.uid] = int(pred == gold)
    out = {}
    for i in projects:

        def both(role, i=i):
            return int(all(keyed[f"{tag}-{i}-{role}-{bit}"] for bit in (0, 1)))

        results = {
            k: both(k) for k in ("read", "closed", "seek", "spent", "found", "absent")
        }
        results["retrieved"] = results["seek"] * results["found"]
        results["withheld"] = results["seek"] * results["absent"]
        results["all"] = int(all(results.values()))
        for k, v in results.items():
            out.setdefault(k, {})[i] = v
    return out


def jobs(seed):
    from campaign import Work
    from redistribute import name
    from skills_probe import LAB
    from width_study import parent

    if seed == 1917:
        yield Work(
            "policy-teacher",
            ROOT / "teacher/complete.json",
            ("./vllm-run", "memory_watch.py", "policy_teacher.py"),
        )
    for model in (parent(seed), name(seed, "retained"), name(seed, "uniform")):
        yield Work(
            "policy-" + model,
            ROOT / model / "complete.json",
            ("./torch-run", "policy_eval.py", model),
            (LAB / model / "export.json",),
        )
    from policy_cross import job as cross
    from policy_geometry import ARMS as GEOMETRY_ARMS
    from policy_geometry import jobs as geometry
    from policy_geometry import name as adjusted
    from policy_public import job as mcp
    from policy_train import ARMS, student, trained

    for arm in ARMS:
        model = trained(seed, arm)
        yield Work(
            "train-" + model,
            LAB / model / "policy.json",
            ("./torch-run", "policy_train.py", str(seed), arm),
            (ROOT / "teacher/fit.json", ROOT / student(seed) / "complete.json"),
        )
        yield Work(
            "eval-" + model,
            ROOT / model / "complete.json",
            ("./torch-run", "policy_eval.py", model),
            (LAB / model / "policy.json",),
        )
        if arm == "soft":
            yield mcp(student(seed))
        yield mcp(model)
        if arm == "keys":
            yield cross(trained(seed, "soft"))
            yield cross(model)
            yield cross(student(seed))
            yield from geometry(seed)
        elif arm in ("shuffled", "hard"):
            yield cross(model)
    for arm in GEOMETRY_ARMS:
        yield cross(adjusted(seed, arm))
        yield mcp(adjusted(seed, arm))
