"""Distinguish following a name from always selecting the first stated quantity."""

import argparse
from itertools import product

from host_snapshot import fingerprint
from inquiry import write
from operand_controls import OUT, config, execute, sample
from operands import ROOT, models, panels, questions
from route_transfer import load_checked
from skills_probe import Case
from teacher_report import scores
from width_study import SEEDS, read


def examples():
    data = []
    original = questions("test")
    names = ("Oslo", "Lima")
    for i in sample("test", 4):
        for bit, (total, a, b) in enumerate(panels()["test"][i]):
            for first, swap, selected in product(range(2), repeat=3):
                values = (b, a) if swap else (a, b)
                x, y = first, 1 - first
                text = f"A museum owns {total} paintings. {names[x]} asks to borrow {values[x]} and {names[y]} asks to borrow {values[y]}. The museum lends the requested paintings to {names[selected]} alone. How many stay at the museum? Give only the integer."
                goal = str(total - values[selected])
                if first == swap == 0:
                    ref = original[6 * i + 2 * selected + bit]
                    if text != ref.prompt or goal != ref.answer:
                        raise ValueError("Mismatch with original decision")
                data.append(
                    Case(
                        f"city-{i}-{bit}-{first}-{swap}-{selected}",
                        str(first ^ selected),
                        text,
                        goal,
                    )
                )
    return data


def summarize(data):
    qs = examples()
    hit = scores(data, qs)
    pred = {r["uid"]: r["pred"].strip() if r["done"] else "" for r in data["rows"]}
    cases = {q.uid: q for q in qs}
    first = second = both = stable = 0
    for i in sample("test", 4):
        valid = True
        for bit, pos, swap in product(range(2), repeat=3):
            keys = [f"city-{i}-{bit}-{pos}-{swap}-{city}" for city in (pos, 1 - pos)]
            x, y = [hit[k] for k in keys]
            first += x
            second += y
            both += x * y
            valid &= bool(x * y)
        stable += valid
    always_first = always_city = 0
    for i in sample("test", 4):
        for bit, swap, city in product(range(2), repeat=3):
            keys = [f"city-{i}-{bit}-{pos}-{swap}-{city}" for pos in range(2)]
            always_city += all(hit[k] for k in keys)
            always_first += all(
                pred[k] == cases[f"city-{i}-{bit}-{pos}-{swap}-{pos}"].answer
                for pos, k in enumerate(keys)
            )
    return first, second, both, stable, always_first, always_city


def run(engine, name, identity):
    if read(ROOT / name / "complete.json")["identity"] != identity:
        raise ValueError("Wrong checkpoint")
    execute(engine, name, "order", examples(), 48)
    if name != "teacher" and fingerprint(engine.model) != identity:
        raise ValueError("Changed weights")
    write(OUT / name / "order-check.json", {"model": identity})


def jobs(seed):
    from campaign import Work

    for name, _ in models(seed):
        yield Work(
            "city-order-" + name,
            OUT / name / "order-check.json",
            ("./torch-run", "operand_order.py", name),
            (ROOT / name / "complete.json",),
        )


def second_answers(data):
    """Classify replies to a request for the second named city."""
    scores(data, examples())
    counts = [0] * 6
    for row in data["rows"]:
        if row["domain"] != "1":
            continue
        i, bit, first, swap, selected = map(int, row["uid"].split("-")[1:])
        t, a, b = panels()["test"][i][bit]
        values = (b, a) if swap else (a, b)
        choices = [
            str(t - values[selected]),
            str(t - values[first]),
            str(t - a - b),
            str(t),
        ]
        text = row["pred"].strip() if row["done"] else ""
        counts[
            choices.index(text) if text in choices else 4 if text.isdecimal() else 5
        ] += 1
    return counts


def report(completed):
    lines, details = [], []
    for name, title, _ in completed:
        folder = OUT / name
        if not (folder / "order-check.json").exists():
            continue
        data = read(folder / "order.json")
        meta = config(name, "order", examples())
        if read(folder / "order-check.json") != {"model": meta["model"]} or any(
            data[k] != v for k, v in meta.items()
        ):
            raise ValueError("Changed order task")
        lines.append(f"| {title} | " + " | ".join(map(str, summarize(data))) + " |")
        details.append(
            f"| {title} | " + " | ".join(map(str, second_answers(data))) + " |"
        )
    doc = [
        "## Which city did the answer follow?",
        "",
        "We saw a large difference between one-city requests. On 16 reused museum families, we independently reverse city order, swap which city receives each amount and change which city is selected. The quantities and correct answers remain exactly checkable.",
        "",
    ]
    if not lines:
        return doc + ["Matched swaps are queued.", ""]
    return doc + [
        "First and Second count correct answers by position of the requested city. Switch counts pairs correct for both choices. Stable requires every version of a family. The final columns hold the requested city fixed across an order reversal. Follow first counts pairs where both answers match using whichever amount appears first. Follow name requires both answers correct for the named city. These are behavioral patterns.",
        "",
        "| Model | First / 128 | Second / 128 | Switch / 128 | Stable / 16 | Follow first / 128 | Follow name / 128 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "What happened on the 128 second-city requests? We classify the number returned by the calculation it matches. An unrelated number cannot tell us which amount the model chose internally.",
        "",
        "| Model | Correct | First city | Both cities | Neither | Other integer | Other or cut off |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *details,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=[n for s in SEEDS for n, _ in models(s)])
    name = parser.parse_args().name
    engine, identity = load_checked(name)
    run(engine, name, identity)
