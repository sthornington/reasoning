"""New matched decisions for independent deployment checks."""

import random
from functools import lru_cache

import interchange as task
from inquiry import write
from skills_probe import digest
from width_study import read

BASE = task.BASE / "order" / "transfer"
KINDS = ("correction", "capacity")
N = 32
COUNT = N * len(KINDS)
SOURCES = ("teacher", "dense")


@lru_cache(None)
def groups():
    rng = random.Random(587342)
    questions = []
    for kind in KINDS:
        for i, start in enumerate(rng.sample(range(21, 68), N)):
            pivot = start + rng.randrange(1, 10)
            fixed = start - 2 if i % 2 else start + 12
            stale = rng.randrange(10, 94)
            while stale in (start, start + 10, pivot, fixed):
                stale = rng.randrange(10, 94)
            labels = "AB" if (i // 2) % 2 else "BA"
            opts = [f"{labels[0]} = yes.", f"{labels[1]} = no."]
            if i % 8 in (0, 1, 6, 7):
                opts.reverse()
            lower = bool((i // 8) % 2)
            rows = []
            for relevant in (True, False):
                for value in (start, start + 10):
                    if kind == "correction":
                        subject = "amber" if relevant else "blue"
                        op = "less" if lower else "more"
                        user = f"The amber crate was logged at {stale} kg. The audit overrides that log with {value} kg. The blue crate weighs {fixed} kg. Does the {subject} crate now weigh {op} than {pivot} kg?"
                        x = value if relevant else fixed
                        yes = x < pivot if lower else x > pivot
                    else:
                        limit = pivot if relevant else fixed
                        op = "fewer than" if lower else "at least"
                        user = f"A hall holds {value} seats in total. A crew reserves {stale % 6 + 1} seats. Are there {op} {limit - stale % 6 - 1} seats left for guests?"
                        left = value - (stale % 6 + 1)
                        bound = limit - (stale % 6 + 1)
                        yes = left < bound if lower else left >= bound
                    rows.append(
                        {
                            "system": task.SYSTEM,
                            "user": user + "\n" + " ".join(opts),
                            "gold": labels[int(not yes)],
                        }
                    )
            questions.append({"kind": kind, "letters": "AB", "rows": rows})
    for g in questions.copy():
        rows = []
        for r in g["rows"]:
            stem, choices = r["user"].rsplit("\n", 1)
            replace = str.maketrans("AB", "KL")
            rows.append(
                {
                    **r,
                    "user": stem + "\n" + choices.translate(replace),
                    "gold": r["gold"].translate(replace),
                }
            )
        questions.append({"kind": g["kind"], "letters": "KL", "rows": rows})
    old = {r["user"] for split in task.N for g in task.groups(split) for r in g["rows"]}
    users = {r["user"] for g in questions for r in g["rows"]}
    if len(users) != COUNT * 8 or users & old:
        raise ValueError("Repeated question")
    return questions


def solved(answers):
    _, bits = task.hits(answers, groups())
    return {
        i
        for i in range(COUNT)
        if all(bits[4 * j + k] for j in (i, i + COUNT) for k in range(4))
    }


def marker(role):
    return BASE / (role + ".json")


def reference(role):
    data = read(marker(role))
    if (
        role not in SOURCES
        or data["model"] != task.spec(role)["source"]
        or data["panel"] != digest(groups())
    ):
        raise ValueError("Wrong fresh reference")
    return solved(data["answers"])


def run(role, engine=None):
    if role not in SOURCES:
        raise ValueError("Unexpected reference")
    if marker(role).exists():
        reference(role)
        return
    if engine is None:
        if role == "teacher":
            from teach_large import LargeTeacher

            engine = LargeTeacher(context=1536, memory_fraction=0.695)
        else:
            engine = task.load_engine(role)
    answers = task.free(engine, groups())
    print("Unseen groups", role, len(solved(answers)), flush=True)
    write(
        marker(role),
        {
            "model": task.spec(role)["source"],
            "panel": digest(groups()),
            "answers": answers,
        },
    )


def job(role):
    from campaign import Work

    driver = (
        ("./vllm-run", "memory_watch.py") if role == "teacher" else ("./torch-run",)
    )
    return Work(
        "order-transfer-" + role, marker(role), (*driver, "order_transfer.py", role)
    )


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
