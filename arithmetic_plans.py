"""Compare model-only answers with independently executing a small, fixed arithmetic language."""

import random
import re
from datetime import date

from challenge import challenge
from inquiry import ROOT, write
from skills_probe import Case, digest, evaluate

DIALECT = (
    "Return one calculation and your answer, separated by =. No prose. Choose one format. "
    "M count each removed = result for count times each minus removed. "
    "D start addition other = result for the absolute difference after addition. "
    "Y year month day year month day = result for completed years between dates. "
    "Use spaces between integers."
)


def execute(text):
    fields = text.strip().split()
    if not fields or fields[0] not in ("M", "D", "Y"):
        return None
    if len(fields) != (7 if fields[0] == "Y" else 4) or not all(
        re.fullmatch(r"[0-9]{1,4}", s) for s in fields[1:]
    ):
        return None
    values = list(map(int, fields[1:]))
    if fields[0] == "Y":
        try:
            a = date(*values[:3])
            b = date(*values[3:])
        except ValueError:
            return None
        return (
            b.year - a.year - int((b.month, b.day) < (a.month, a.day))
            if b >= a
            else None
        )
    x, y, z = values
    if fields[0] == "M":
        return x * y - z
    return abs(x + y - z)


def hard_examples():
    examples = []
    for r in challenge():
        if r.domain == "rank":
            continue
        values = [int(x) for x in re.findall("[0-9]+", r.prompt)]
        if r.domain == "difference":
            values = values[1:] + values[:1]
        program = (
            {"anniversary": "Y", "difference": "D", "rate": "M"}[r.domain]
            + " "
            + " ".join(map(str, values))
        )
        assert str(execute(program)) == r.answer
        examples.append((r, program))
    return examples


def signature(program):
    op, *nums = program.split()
    values = list(map(int, nums))
    if op in ("M", "D"):
        values[:2] = sorted(values[:2])
    return (op, *values)


def examples(split):
    if split == "hard":
        return hard_examples()
    if split not in ("fit", "fresh"):
        raise ValueError(split)
    rng = random.Random({"fit": 778213, "fresh": 56671}[split])
    from training_sets import sets

    used = {signature(p) for r, p in hard_examples()}
    for part, items in sets().items():
        for r in items:
            if r.domain not in ("rate", "difference", "anniversary"):
                continue
            op = {"anniversary": "Y", "difference": "D", "rate": "M"}[r.domain]
            nums = re.findall("[0-9]+", r.prompt)
            if op == "D" and part == "dev":
                nums = nums[1:] + nums[:1]
            used.add(signature(op + " " + " ".join(nums)))
    if split == "fit":
        used.update(signature(p) for r, p in examples("fresh"))
    result = []
    for domain in ("rate", "anniversary", "difference"):
        for i in range(256 if split == "fit" else 64):
            while True:
                if domain == "rate":
                    a, b = rng.randrange(5, 27), rng.randrange(3, 18)
                    c = rng.randint(2, min(a * b - 2, 62))
                    plans = [f"M {a} {b} {k}" for k in (c, c + 1)]
                    if split == "fresh":
                        template = f"A service ran {a} jobs which created {b} files each. After discarding {{}} files, how many remain?"
                    elif i % 2:
                        template = f"A pallet has {a} cartons of {b} jars. How many unbroken jars if {{}} broke?"
                    else:
                        template = f"The price is {b} credits for each of {a} tickets. How much is charged after a discount of {{}} credits?"
                    queries = [template.format(n) for n in (c, c + 1)]
                elif domain == "anniversary":
                    year = rng.randint(1810, 2000)
                    month = rng.randint(1, 12)
                    day = rng.randint(2, 27)
                    later = year + rng.randint(9, 93)
                    start = f"{year}-{month:02}-{day:02}"
                    visits = [(month, day - 1), (month, day)]
                    if split == "fit" and i % 3 == 2:
                        visits = [
                            (rng.randrange(1, month + 1), day - 1),
                            (rng.randrange(month, 13), day + 1),
                        ]
                    plans = [
                        f"Y {year} {month} {day} {later} {m} {d}" for m, d in visits
                    ]
                    if split == "fresh":
                        template = f"At the exhibit opening on {start} the clock was new. On {{}} how old was it in complete years?"
                    elif i % 2:
                        template = f"A patent was issued {start}. How many full years had passed by {{}}?"
                    else:
                        template = f"An employee started on {start} and resigned on {{}}. How many entire years did they serve?"
                    queries = [
                        template.format(f"{later}-{m:02}-{d:02}") for m, d in visits
                    ]
                else:
                    x, add = rng.randrange(35, 210), rng.randrange(10, 57)
                    z = x + add + rng.choice([-1, 1]) * rng.randrange(2, 43)
                    plans = [f"D {x} {k} {z}" for k in (add, add + 1)]
                    if split == "fresh":
                        template = f"The East branch sold {z} memberships. West sold {x} plus another {{}}. What was the sales margin between the two branches?"
                    elif i % 2:
                        template = f"A bag has {x} beads and gets {{}} more. A second has {z}. What is the difference between the final counts?"
                    else:
                        template = f"One team collected {z} shells. Their opponents collected {x}, then {{}} more. How far apart are their totals?"
                    queries = [template.format(n) for n in (add, add + 1)]
                if all(signature(p) not in used for p in plans):
                    used.update(map(signature, plans))
                    break
            for j, (q, p) in enumerate(zip(queries, plans, strict=True)):
                result.append(
                    (
                        Case(
                            f"{split}-{domain}-{i}-{j}",
                            domain,
                            q + " Give only the integer.",
                            str(execute(p)),
                        ),
                        p,
                    )
                )
    return result


def plan_prompt(row):
    question = row.prompt.rsplit(" Give only the ", 1)[0]
    return DIALECT, question


def run_plans(engine, items, path):
    data = []
    for i in range(0, len(items), 32):
        chunk = items[i : i + 32]
        answers = engine.generate([plan_prompt(r) for r, p in chunk], 48)
        for (r, plan), (text, _, done) in zip(chunk, answers, strict=True):
            program, eq, answer = text.partition("=")
            result = execute(program) if done and eq else None
            data.append(
                {
                    "uid": r.uid,
                    "family": r.domain,
                    "done": done,
                    "valid": result is not None,
                    "faithful": result is not None
                    and signature(program) == signature(plan),
                    "unaided": bool(done and eq and answer.strip() == r.answer),
                    "tool": result is not None and str(result) == r.answer,
                }
            )
    write(path, {"digest": digest(items), "rows": data})
    print(
        path.stem,
        len(data),
        {k: sum(x[k] for x in data) for k in ("valid", "unaided", "tool", "faithful")},
        flush=True,
    )


def assess(engine, label):
    root = ROOT / "arithmetic" / label
    for part in ("hard", "fresh"):
        items = examples(part)
        direct = root / f"{part}-direct.json"
        if not direct.exists():
            evaluate(engine, [r for r, _ in items], direct)
        path = root / f"{part}-plans.json"
        if not path.exists():
            run_plans(engine, items, path)
