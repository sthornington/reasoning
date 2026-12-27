"""Cross the position of a report with a single condition, measurement or budget change."""

import argparse
import random
from functools import lru_cache
from itertools import product

from compact_transfer import ROOT as BASE
from compact_transfer import inputs, model, verify
from condition_study import SETS as PREVIOUS
from condition_study import panel as prior
from evidence_policy import ACTIONS, LIMIT, RULE, Decision, all_sets
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import SEEDS, read

ROOT = BASE / "eligibility"
PANELS = {
    "map": (12, 431587, ("blue", "green"), ("black", "white")),
    "replicate": (24, 345121, ("yellow", "red"), ("pink", "brown")),
    "audit": (24, 528419, ("orange", "purple"), ("gray", "gold")),
}
SIZE = 32


@lru_cache(maxsize=1)
def generate():
    seen = {q.name for rows in all_sets().values() for q in rows}
    seen.update(q.name for tag in PREVIOUS for q in prior(tag))
    out = {}
    for split, (n, s, *pairs) in PANELS.items():
        rng = random.Random(s)
        items = []
        for i in range(n):
            while True:
                name = "".join(
                    rng.choice("bcdfghjklmnprstv") + rng.choice("aeiou")
                    for _ in range(3)
                ).capitalize()
                if name not in seen:
                    seen.add(name)
                    break
            words = pairs[i % 2]
            direction, metric = (("higher", "rating"), ("lower", "cost"))[i // 2 % 2]
            code = rng.randrange(110, 990)
            low = rng.randint(20, 76)
            b = low + rng.randint(1, 9)
            for first, calls, bit, req, obs in product(range(2), repeat=5):
                a = low + 10 * bit
                ask = f"Project {name} needs {direction} {metric}. Only {words[req]} measurements count."
                card = f"Report {code}, {words[obs]} conditions. A {a}, B {b}."
                if split == "audit":
                    ask = f"For project {name}, choose the option with {direction} {metric}. Use only the {words[req]} readings."
                    card = (
                        f"Report {code} lists the {words[obs]} readings. B {b}, A {a}."
                    )
                text = (
                    "\n".join([card, ask] if first else [ask, card])
                    + f"\nCalls remaining: {calls}."
                )
                winner = "A" if (a > b) == (direction == "higher") else "B"
                gold = (
                    f"{winner} {code}" if req == obs else f"F {name}" if calls else "U"
                )
                role = (("spent", "seek"), ("closed", "read"))[req == obs][calls]
                items.append(
                    Decision(
                        f"{split}-{i}-{first}{calls}{bit}{req}{obs}",
                        role,
                        name,
                        text,
                        gold,
                    )
                )
        out[split] = tuple(items)
    return out


def protocol(split):
    return digest((RULE, ACTIONS, LIMIT, generate()[split]))


def students(seed):
    from compact_transfer import PATH_EDITS

    return {
        inputs(seed, "joint")[0]: f"2.63B transplant · {seed}",
        **{
            model(seed, k): f"{title} · {seed}"
            for k, title in {
                "joint": "2.45B transplant",
                "protect": "Initial map",
                "mentor": "Deliberating labels",
                "direct": "Direct labels",
                "randomheads": "Random heads",
                "thin": "1.96B transplant",
                "thinmentor": "1.96B deliberating labels",
                **PATH_EDITS,
            }.items()
        },
    }


def identity(name):
    if name == "teacher":
        return path_for(name).name
    return (
        verify(name)
        if name.startswith("compact_")
        else read(LAB / name / "export.json")["digest"]
    )


def score(rows):
    exact = set()
    losses = [0, 0]
    cuts = 0
    for i, (q, r) in enumerate(zip(generate()["audit"], rows, strict=True)):
        if q.uid != r["uid"] or not 0 <= r["length"] <= LIMIT:
            raise ValueError("Misaligned audit response")
        if not r["done"]:
            cuts += 1
        elif q.gold == r["text"].strip():
            exact.add(i)
        elif q.role in ("spent", "seek") and r["text"].split()[:1] in (["A"], ["B"]):
            losses[(i % SIZE) // 16] += 1
    pairs = {i for i in exact if not i & 16 and (i ^ 16) in exact}
    projects = {
        i
        for i in range(len(rows) // SIZE)
        if all(i * SIZE + j in pairs for j in range(16))
    }
    return exact, pairs, projects, losses, cuts


def record(name):
    data = read(ROOT / name / "audit.json")
    if data["model"] != identity(name) or data["protocol"] != protocol("audit"):
        raise ValueError("Different wording or checkpoint")
    return score(data["rows"])


def audit(name, engine=None):
    fp = identity(name)
    if name == "teacher":
        if engine is None:
            from teach_large import LargeTeacher

            engine = LargeTeacher(context=1536, memory_fraction=0.695)
    else:
        if engine is not None:
            raise ValueError("Reload an independent student")
        engine, loaded = load_checked(name)
        if loaded != fp:
            raise ValueError("Different compressed export")
    if engine.thinking:
        raise ValueError("Direct mode required")
    rows = []
    qs = generate()["audit"]
    for start in range(0, len(qs), SIZE):
        group = qs[start : start + SIZE]
        observations = engine.generate([(RULE, q.user) for q in group], LIMIT)
        for q, (s, length, done) in zip(group, observations, strict=True):
            rows.append(
                {
                    "uid": q.uid,
                    "text": s.strip() if done else "",
                    "done": done,
                    "length": length,
                }
            )
    result = score(rows)
    if name != "teacher" and fingerprint(engine.model) != fp:
        raise RuntimeError("Audit changed weights")
    print("Order audit", name, *(len(v) for v in result[:3]), *result[3:], flush=True)
    write(
        ROOT / name / "audit.json",
        {"model": fp, "protocol": protocol("audit"), "rows": rows},
    )


def job(name):
    from campaign import Work

    teacher = name == "teacher"
    runner = ("./vllm-run", "memory_watch.py") if teacher else ("./torch-run",)
    deps = () if teacher else (LAB / name / "export.json",)
    return Work(
        "eligibility-" + name,
        ROOT / name / "audit.json",
        (*runner, "eligibility.py", name),
        deps,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "name", choices=["teacher", *(n for s in SEEDS for n in students(s))]
    )
    audit(p.parse_args().name)
