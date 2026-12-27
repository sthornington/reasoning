"""Separate choosing the applicable quantities from the arithmetic on those quantities."""

import random
import re
from functools import lru_cache

from conditional_width import SIZE
from core_eval import SYSTEM
from skills_probe import Case, digest, generate_cases
from subtraction import inputs as prior
from width_study import ROOT as WIDTH
from width_study import label, parent

ROOT = WIDTH / "operands"
COUNTS = {"fit": 64, "map": 16, "replicate": 32, "test": 48, "blind": 48}
TESTS = ("test", "blind")
ROLES = ("left", "right", "both")
BUDGET = 12
ARMS = ("soft", "shuffle", "keys", "late", "random")
TITLES = {
    "soft": "Mapped, teacher",
    "shuffle": "Mapped, shuffled",
    "keys": "Mapped, keys",
    "late": "Late, teacher",
    "random": "Random, teacher",
}


def source(seed):
    return label(seed, SIZE, "conditional")


def model(seed, arm):
    return f"operand_{seed}_{arm}"


def models(seed):
    yield parent(seed), "3.22B parent"
    yield source(seed), "2.45B conditional"
    for arm in ARMS:
        yield model(seed, arm), TITLES[arm]


def key(t, a, b):
    return (t, min(a, b), max(a, b))


@lru_cache(maxsize=1)
def panels():
    used = {
        key(*map(int, re.findall(r"\d+", q.prompt)))
        for tag in ("fit", "dev", "test")
        for q in generate_cases(tag, 48, ("inventory",))
    }
    for group in prior().values():
        for t, a, b, d in group:
            used.update([key(t, a, b), key(t, a, b + d)])
    data = {}
    rng = random.Random(91294177)
    for split, count in COUNTS.items():
        items = []
        for i in range(count):
            axis = i % 2
            delta = (1, 10)[i // 2 % 2]
            while True:
                a, b = rng.sample(range(11, 36), 2)
                t = rng.randint(65, 99)
                x, y = (a + delta, b) if axis == 0 else (a, b + delta)
                if (
                    t - x - y < 10
                    or x == y
                    or (a // 10 != x // 10 or b // 10 != y // 10)
                    and delta == 1
                ):
                    continue
                keys = {key(t, a, b), key(t, x, y)}
                if len(keys) == 2 and not keys & used:
                    used.update(keys)
                    break
            items.append(((t, a, b), (t, x, y)))
        data[split] = tuple(items)
    return data


def prompt(split, t, a, b, role):
    if split == "fit":
        first = f"A store has {t} pens. The red order needs {a} pens. The blue order needs {b} pens."
        action = ("the red order only", "the blue order only", "both orders")[role]
        return f"{first} Ship {action}. How many pens remain? Give only the integer."
    if split in ("map", "replicate"):
        first = f"There are {t} seats available. Group A wants {a} seats and group B wants {b} seats."
        action = ("A", "B", "both")[role]
        return f"{first} Confirmed groups: {action}. How many seats remain after seating just the confirmed groups? Give only the integer."
    if split == "test":
        action = ("Oslo alone", "Lima alone", "both cities")[role]
        return f"A museum owns {t} paintings. Oslo asks to borrow {a} and Lima asks to borrow {b}. The museum lends the requested paintings to {action}. How many stay at the museum? Give only the integer."
    if split == "blind":
        action = (
            "the gloves but not the hat",
            "the hat but not the gloves",
            "both items",
        )[role]
        return f"I buy {action}. A hat costs {b} dollars and gloves cost {a} dollars. I started with {t} dollars. How many dollars do I have left? Give only the integer."
    raise ValueError(split)


def questions(split):
    return [
        Case(
            f"pick-{split}-{i}-{role}-{bit}",
            role,
            prompt(split, t, a, b, j),
            str((t - a, t - b, t - a - b)[j]),
        )
        for i, pair in enumerate(panels()[split])
        for j, role in enumerate(ROLES)
        for bit, (t, a, b) in enumerate(pair)
    ]


def protocol(split):
    return digest((SYSTEM, questions(split), BUDGET))


def training(q):
    return {"system": SYSTEM, "user": q.prompt, "gold": q.answer}


def digit_ids(tok):
    space = tok.encode(" ", add_special_tokens=False)
    ids = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
    if (
        len(space) != 1
        or any(len(x) != 1 for x in ids)
        or len({x[0] for x in ids}) != 10
    ):
        raise ValueError("Digits are not individually addressable")
    digits = [x[0] for x in ids]
    for i in range(10, 100):
        if tok.encode(" " + str(i), add_special_tokens=False) != space + [
            digits[i // 10],
            digits[i % 10],
        ]:
            raise ValueError("Unexpected digit boundaries")
    return digits


def metrics(split, record):
    from teacher_report import scores

    qs = questions(split)
    hits = scores(record, qs)
    answers = {r["uid"]: r["pred"].strip() if r["done"] else "" for r in record["rows"]}
    metrics = {k: {} for k in (*ROLES, "one", "use", "ignore", "all")}
    shortcuts = 0
    for i, pair in enumerate(panels()[split]):
        for j, role in enumerate(ROLES):
            group = qs[6 * i + 2 * j : 6 * i + 2 * j + 2]
            metrics[role][i] = int(all(hits[q.uid] for q in group))
            if role == "both":
                for q, (t, a, b) in zip(group, pair, strict=True):
                    shortcuts += answers[q.uid] in (str(t - a), str(t - b))
        metrics["use"][i] = metrics[ROLES[i % 2]][i]
        metrics["ignore"][i] = metrics[ROLES[1 - i % 2]][i]
        metrics["one"][i] = metrics["left"][i] * metrics["right"][i]
        metrics["all"][i] = metrics["one"][i] * metrics["both"][i]
    return metrics, shortcuts


def jobs(seed):
    from campaign import Work
    from skills_probe import LAB
    from width_study import SEEDS

    if seed == SEEDS[0]:
        yield Work(
            "operand-teacher",
            ROOT / "teacher/complete.json",
            ("./vllm-run", "memory_watch.py", "operand_eval.py", "teacher"),
        )
    marker = ROOT / str(seed) / "scan.json"
    needs = tuple(LAB / x / "export.json" for x in (parent(seed), source(seed)))
    if seed != SEEDS[0]:
        needs += (ROOT / str(SEEDS[0]) / "scan.json",)
    yield Work(
        f"operand-map-{seed}",
        marker,
        ("./torch-run", "operand_probe.py", str(seed)),
        needs,
    )
    for name, _ in models(seed):
        if name.startswith("operand_"):
            arm = name.split("_")[-1]
            yield Work(
                "train-" + name,
                LAB / name / "operand.json",
                ("./torch-run", "operand_fit.py", str(seed), arm),
                (
                    marker,
                    ROOT / "teacher/fit.json",
                    ROOT / source(seed) / "complete.json",
                ),
            )
        yield Work(
            "eval-" + name,
            ROOT / name / "complete.json",
            ("./torch-run", "operand_eval.py", name),
            (LAB / name / "export.json",),
        )
