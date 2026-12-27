"""Counterbalanced command grammars for checking premature and delayed stopping."""

import random
import re
from dataclasses import dataclass
from functools import lru_cache

from argument_study import LIMIT, SYSTEM, panel
from argument_study import ROOT as ARGUMENTS
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import digest
from width_study import read

ROOT = ARGUMENTS / "boundary"
FRESH = """
Atlas Aurora Bear Blue Brown Castle Center Club Code Copper Coral Crown Delta Diamond
Eagle East Echo Eden Energy Falcon Fire Fish Fox Garden Gate Gold Green Harbor Hill
Home Ice Iron Island Lake Light Lion Lunar Market Moon Mountain North Ocean Orange Pearl
Port Purple Queen Rain Red River Road Rock Royal Sea Shadow Silver Sky Snow Solar South
Star Stone Storm Sun Tower Valley West White Wind Wolf Wood World Yellow Zero City Bridge
Park Point Clear Flat Cloud Sand Spring Summer Winter Fall Air Space Water Glass Board
Flower Book Hope Dream Music Magic Hero Nova Radio Paper Forest Violet Peak Thunder
Black Summit Brave Bright Block Pepper Capital Angel Temple Bell Liberty Dawn Bay Field
Flash Crane King Dove Tree Mint Leaf Night Salt Tiger Globe
""".split()  # noqa: SIM905


@dataclass(frozen=True)
class Case:
    uid: str
    system: str
    user: str
    prefix: str
    gold: str


@lru_cache(maxsize=3)
def trials(split):
    if split == "fresh":
        rng = random.Random(89171451)
        examples = [
            (name, rng.randint(21, 92)) for name in rng.sample(sorted(set(FRESH)), 48)
        ]
    else:
        if split not in ("fit", "replicate"):
            raise ValueError(split)
        examples = [
            (q.a, int(re.search(r"above (\d+)", q.user).group(1)))
            for q in panel(split)[::8]
        ]
    result = []
    for i, (name, number) in enumerate(examples):
        user = (
            f"Check whether attendance for {name} exceeds {number}."
            if split == "fresh"
            else f"Is attendance for {name} above {number}?"
        )
        prefix = "FACT " + name
        for rev in (0, 1):
            options = ("FACT Name", "FACT Name Threshold")
            rule = (
                f"Use format {{key}} for this lookup. Format A requires exactly {options[rev]}. "
                f"Format B requires exactly {options[1 - rev]}. Name is the member. Threshold is the cutoff in the question. Do not add other text."
            )
            for j in (0, 1):
                system = rule.format(key="AB"[j])
                answer = prefix + (f" {number}" if rev != j else "")
                result.append(
                    Case(
                        f"{split}-{i}-{rev}-{j}",
                        system,
                        user + "\nNext action?",
                        prefix,
                        answer,
                    )
                )
        result.append(
            Case(f"{split}-{i}-plain", SYSTEM, user + "\nNext action?", prefix, prefix)
        )
        value = number + (2 if i % 2 else -2)
        code = 123 + i
        response = ("YES" if value > number else "NO") + f" {code}"
        details = f"Registration for {name}. Member {code}. Month 2009-12.\nAttendance for 2009-12 was {value}."
        result.append(
            Case(
                f"{split}-{i}-read",
                SYSTEM,
                user + "\n" + details + "\nNext action?",
                response,
                response + f" {value}",
            )
        )
    return tuple(result)


def protocol(split):
    return digest((trials(split), LIMIT))


def scores(record):
    if record["protocol"] != protocol("fresh"):
        raise ValueError("Wrong stopping panel")
    hits = []
    for q, r in zip(trials("fresh"), record["rows"], strict=True):
        if q.uid != r["uid"]:
            raise ValueError("Response order changed")
        hits.append(bool(r["done"] and r["text"] == q.gold))
    return {
        label: {i: all(hits[6 * i + j] for j in indices) for i in range(len(hits) // 6)}
        for label, indices in {
            "end": (0, 3),
            "more": (1, 2),
            "switch": (0, 1, 2, 3),
            "plain": (4,),
            "read": (5,),
            "all": tuple(range(6)),
        }.items()
    }


def evaluate(engine, name, identity):
    qs = trials("fresh")
    folder = ROOT / name
    file = folder / "complete.json"
    partial = folder / "progress.json"
    data = (
        read(file)
        if file.exists()
        else read(partial)
        if partial.exists()
        else {"model": identity, "protocol": protocol("fresh"), "rows": []}
    )
    rows = data["rows"]
    if (
        data["model"] != identity
        or data["protocol"] != protocol("fresh")
        or [r["uid"] for r in rows] != [q.uid for q in qs[: len(rows)]]
    ):
        raise ValueError("Changed stopping comparison")
    for j in range(len(rows), len(qs), 48):
        group = qs[j : j + 48]
        outs = engine.generate([(q.system, q.user) for q in group], LIMIT)
        for q, (text, n, done) in zip(group, outs, strict=True):
            rows.append(
                {
                    "uid": q.uid,
                    "done": done,
                    "text": text.strip() if done else "",
                    "tokens": n,
                }
            )
        write(partial, data)
    print(
        "Stopping",
        name,
        [sum(col.values()) for col in scores(data).values()],
        flush=True,
    )
    if name != "teacher" and fingerprint(engine.model) != identity:
        raise RuntimeError("Changed student")
    if not file.exists():
        partial.replace(file)


def job(name):
    from campaign import Work
    from evidence_policy import ROOT as policies

    base = policies if name.startswith("policy_") else ARGUMENTS
    return Work(
        f"boundary-{name}",
        ROOT / name / "complete.json",
        ("./torch-run", "stop_study.py", name),
        (base / name / "complete.json",),
    )


if __name__ == "__main__":
    import sys

    name = sys.argv[1]
    engine, fp = load_checked(name)
    evaluate(engine, name, fp)
