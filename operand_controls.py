"""Cross three renderings on identical purchases and test a larger answer budget."""

import argparse
import random
import time
from itertools import product

from core_eval import SYSTEM
from extended_study import BATCH, LIMIT, configure, generate
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from operands import (
    BUDGET,
    COUNTS,
    ROOT,
    TESTS,
    model,
    panels,
    protocol,
    questions,
    source,
)
from route_transfer import load_checked
from skills_probe import Case, digest
from teach_large import LargeTeacher
from teacher_report import scores
from width_study import SEEDS, parent, read

OUT = ROOT / "renderings"
CELLS = tuple("".join(bits) for bits in product("01", repeat=3))


def sample(tag, n):
    rng = random.Random({"test": 988810, "blind": 884599}[tag])
    return sorted(
        i for stratum in range(4) for i in rng.sample(range(stratum, COUNTS[tag], 4), n)
    )


def crossed():
    originals = questions("blind")
    data = []
    for i in sample("blind", 4):
        for cell in CELLS:
            only, reverse, late = map(int, cell)
            for j in range(2):
                for bit, (t, a, b) in enumerate(panels()["blind"][i]):
                    original = originals[6 * i + j * 2 + bit]
                    buy = ("the gloves but not the hat", "the hat but not the gloves")[
                        j
                    ]
                    if only:
                        buy = ("only the gloves", "only the hat")[j]
                    prices = f"A hat costs {b} dollars and gloves cost {a} dollars."
                    if reverse:
                        prices = f"Gloves cost {a} dollars and a hat costs {b} dollars."
                    instruction = f"I buy {buy}."
                    amounts = f"{prices} I started with {t} dollars."
                    first, second = (
                        (amounts, instruction) if late else (instruction, amounts)
                    )
                    text = f"{first} {second} How many dollars do I have left? Give only the integer."
                    if cell == "000" and text != original.prompt:
                        raise ValueError("Rendering drifted")
                    data.append(
                        Case(f"{original.uid}-{cell}", cell, text, original.answer)
                    )
    return data


def longer():
    return [
        q
        for tag in TESTS
        for i in sample(tag, 2)
        for q in questions(tag)[6 * i : 6 * i + 6]
    ]


def config(name, kind, qs):
    info = read(ROOT / name / "complete.json")
    if info["budget"] != BUDGET or info["tests"] != [protocol(k) for k in TESTS]:
        raise ValueError("Original questions changed")
    return {
        "model": info["identity"],
        "kind": kind,
        "system": digest(SYSTEM),
        "limit": LIMIT if kind == "long" else BUDGET,
        "digest": digest(qs),
    }


def execute(engine, name, kind, qs, batch_size):
    meta = config(name, kind, qs)
    path = OUT / name / f"{kind}.json"
    partial = path.with_suffix(".partial")
    data = (
        read(path)
        if path.exists()
        else read(partial)
        if partial.exists()
        else dict(**meta, rows=[], seconds=0)
    )
    rows = data["rows"]
    if any(data[k] != v for k, v in meta.items()) or [r["uid"] for r in rows] != [
        q.uid for q in qs[: len(rows)]
    ]:
        raise ValueError("Broken control run")
    for i in range(len(rows), len(qs), batch_size):
        start = time.monotonic()
        rows.extend(generate(engine, qs[i : i + batch_size], meta["limit"]))
        data["seconds"] += time.monotonic() - start
        write(partial, data)
        print(name, kind, len(rows), round(data["seconds"], 1), flush=True)
    scores(data, qs)
    if not path.exists():
        partial.replace(path)


def attention(seed):
    from binding import TITLES, export

    for arm in ("guard", "half", "focus"):
        yield export(seed, arm), f"{TITLES[arm]} · {seed}", seed


def names(seed):
    return (("teacher",) if seed == SEEDS[0] else ()) + (
        parent(seed),
        source(seed),
        model(seed, "soft"),
        model(seed, "keys"),
        *(name for name, _, _ in attention(seed)),
    )


def jobs(seed):
    from binding import ROOT as attention_root
    from campaign import Work

    for name in names(seed):
        runner = (
            ("./vllm-run", "memory_watch.py") if name == "teacher" else ("./torch-run",)
        )
        yield Work(
            "operand-control-" + name,
            OUT / name / "complete.json",
            (*runner, "operand_controls.py", name),
            (
                (attention_root if name.startswith("bind_") else ROOT)
                / name
                / "complete.json",
            ),
        )


def student_jobs(seed, early):
    from binding import export

    first = {source(seed), export(seed, "guard")}
    for job in jobs(seed):
        name = job.key.removeprefix("operand-control-")
        if name != "teacher" and (name in first) == early:
            yield job


def run(name):
    if name == "teacher":
        engine = LargeTeacher(context=1536, memory_fraction=0.695)
        identity = path_for(name).name
    else:
        engine, identity = load_checked(name)
    if name.startswith("bind_"):
        from binding import ROOT as attention_root
        from operand_eval import direct

        if read(attention_root / name / "complete.json")["model"] != identity:
            raise ValueError("Different attention model")
        direct(engine, name, identity)
    if read(ROOT / name / "complete.json")["identity"] != identity:
        raise ValueError("Different checkpoint")
    if name == "teacher":
        from operand_order import run as check_order

        check_order(engine, name, identity)
    execute(engine, name, "cross", crossed(), 48)
    if name == "teacher":
        from binding_eval import teacher
        from binding_joint import run as check_joint

        teacher(engine)
        check_joint("teacher", engine)
        engine.thinking = True
    else:
        configure(engine)
    execute(engine, name, "long", longer(), 24 if name == "teacher" else BATCH)
    if name != "teacher" and fingerprint(engine.model) != identity:
        raise RuntimeError("Evaluation mutated weights")
    write(OUT / name / "complete.json", {"model": identity})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=[x for seed in SEEDS for x in names(seed)])
    run(p.parse_args().model)
