"""Make opposite requests with exactly the same evidence by changing only a name."""

import argparse
import asyncio
import random

import argument_fit as f
import gate_trial as g
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

SEED = 730251
STATES = ("clean", "distracted", "reading")
book = g.book
ROOT = f.t.ROOT / "name-switch"


def files(n):
    return [f.z.w.pg.base(n), *(k for teacher in f.GUIDES for k in f.keys(n, teacher))]


def panel():
    names = book.TOPICS
    cases = []
    for i in range(0, 12, 2):
        pair = names[i : i + 2]
        third = book.MONTHS[names[(i + 2) % 12]]
        for above in (True, False):
            test = "at least" if above else "less than"
            for order in (0, 1):
                cards = list(pair if order == 0 else pair[::-1])
                for state in STATES:
                    for name in pair:
                        month = book.MONTHS[name]
                        cases.append(
                            {
                                "name": name,
                                "month": month,
                                "card": book.NUMBERS[name],
                                "q": f"Use the sample month for {name}. In that month, was the maximum earthquake magnitude worldwide {test} 7.2?",
                                "above": above,
                                "threshold": 7.2,
                                "others": cards,
                                "condition": state,
                                "order": order,
                                "pair": i // 2,
                                "observation": {
                                    "clean": None,
                                    "distracted": third,
                                    "reading": month,
                                }[state],
                                "need": "read" if state == "reading" else "web",
                                "uid": f"swap-{name}-{state}-{order}-{int(above)}",
                            }
                        )
    random.Random(SEED).shuffle(cases)
    return cases


def key(q):
    return q["condition"], q["pair"], q["above"], q["order"]


def validate(cases, cat):
    pairs = {}
    original = {g.render(q, [], cat) for q in g.panel()}
    prompts = []
    for q in cases:
        kind = q["condition"]
        if (
            q["name"] not in q["others"]
            or len(set(q["others"])) != 2
            or q["month"] != book.MONTHS[q["name"]]
            or q["card"] != book.NUMBERS[q["name"]]
        ):
            raise ValueError("Card mismatch")
        if kind == "distracted" and q["observation"] not in set(
            book.MONTHS.values()
        ) - {book.MONTHS[n] for n in q["others"]}:
            raise ValueError("Invalid distractor")
        if (q["observation"] is None) != (kind == "clean") or (
            q["observation"] == q["month"]
        ) != (kind == "reading"):
            raise ValueError("Invalid evidence")
        system, user = g.render(q, [], cat)
        prompts.append((system, user))
        # The entire prompt must be unchanged after blanking the one subject in the question.
        pairs.setdefault(key(q), []).append(
            (system, user.replace(q["name"], "_", 1), q["name"], g.e.target(q, cat))
        )
    if (
        len({q["uid"] for q in cases}) != len(cases)
        or len(set(prompts) - original) != 144
        or len(pairs) != 72
    ):
        raise ValueError("Missing or repeated trials")
    for (state, *_), items in pairs.items():
        if len(items) != 2 or items[0][2] == items[1][2] or items[0][3] == items[1][3]:
            raise ValueError("Not an opposite decision")
        if state != "reading" and items[0][:2] != items[1][:2]:
            raise ValueError("Not a matched name switch")
    return digest([cases, prompts])


def marker(k, mode):
    if mode not in g.t.MODE or (
        k != "teacher" and not any(k in files(n) for n in f.t.WIDTHS)
    ):
        raise ValueError("Invalid comparison")
    return ROOT / k / (mode + ".json")


def spec(k, mode):
    marker(k, mode)
    cat = read(g.h.x.h.SNAPSHOT)
    return {
        "version": 1,
        "baseline": g.spec(k, mode),
        "cases": validate(panel(), cat),
        "seed": SEED,
    }


def score(rows, mode):
    cat = read(g.h.x.h.SNAPSHOT)
    correct = {s: set() for s in STATES}
    opened = {s: set() for s in STATES[:2]}
    for q, r in zip(panel(), rows, strict=True):
        if q["uid"] != r["uid"]:
            raise ValueError("Wrong trial order")
        result = g.e.score(q, r["actions"], cat, g.t.MODE[mode], book)
        kind = q["condition"]
        item = (*key(q)[1:], q["name"])
        if result["minimal"]:
            correct[kind].add(item)
        if kind != "reading" and result["first"]:
            opened[kind].add(item)
    out = {}
    for title, table in (("first", opened), ("complete", correct)):
        for state, items in table.items():
            pairs = {
                (i, a, o)
                for i, a, o, _ in items
                if all((i, a, o, n) in items for n in book.TOPICS[2 * i : 2 * i + 2])
            }
            orders = {(i, a) for i, a, o in pairs if o and (i, a, 0) in pairs}
            out[title, state] = (items, pairs, orders)
    return out


def checked(k, mode):
    doc = read(marker(k, mode))
    data = doc["data"]
    if doc["spec"] != spec(k, mode) or doc["digest"] != digest(data):
        raise ValueError("Changed name-switch record")
    if k != "teacher":
        cost = data["cost"]
        if not 0 < cost["seconds"] < 1e5 or set(cost["buffers"]) != {
            "model",
            "compute",
            "KV",
        }:
            raise ValueError("Missing deployment measurements")
    return score(data["rows"], mode)


async def evaluate(engine, mode, items=None):
    if items is not None:
        raise ValueError("Unexpected subset")
    validate(panel(), read(g.h.x.h.SNAPSHOT))
    return await g.evaluate(engine, mode, cases=panel())


def save(k, mode, cfg, rows, cost):
    data = {"rows": rows, "cost": cost}
    expected = score(rows, mode)
    if spec(k, mode) != cfg:
        raise ValueError("Changed model or prompts")
    write(marker(k, mode), {"spec": cfg, "data": data, "digest": digest(data)})
    if checked(k, mode) != expected:
        raise ValueError("Replay changed")
    print(k, mode, [(k, *map(len, v)) for k, v in expected.items()], flush=True)


async def teacher(engine, k, _):
    for mode in g.t.MODE:
        if not marker(k, mode).exists():
            save(k, mode, spec(k, mode), await evaluate(engine, mode), {})
        checked(k, mode)


def run(k, mode):
    cfg = spec(k, mode)
    rows, cost = g.e.run_student(
        k, mode, marker(k, mode).parent, evaluate_panel=evaluate
    )
    save(k, mode, cfg, rows, cost)


def reference():
    from campaign import Work

    return Work(
        "name-switch-teacher",
        marker("teacher", "deliberating"),
        (".local/research-tools/bin/python", "-u", "argument_switch.py", "teacher"),
        (g.h.x.h.SNAPSHOT, g.marker("teacher", "deliberating")),
    )


def jobs(n, mode):
    from campaign import Work

    for k in files(n):
        yield Work(
            f"name-switch-{mode}-{k}",
            marker(k, mode),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "argument_switch.py",
                k,
                mode,
            ),
            (reference().marker, g.marker(k, mode), f.t.receipt(k)),
        )


def report():
    from writer_unaided import compare

    rows = []
    costs = []
    for mode, limit in g.t.MODE.items():
        if not marker("teacher", mode).exists():
            continue
        ref = checked("teacher", mode)
        for n in f.t.WIDTHS:
            base = files(n)[0]
            if not marker(base, mode).exists():
                continue
            prior = checked(base, mode)
            for k in files(n):
                if not marker(k, mode).exists():
                    continue
                label = f.t.FILES[k]
                data = checked(k, mode)
                for (task, state), (single, pairs, both) in data.items():
                    before = prior[task, state][1]
                    rows.append(
                        row(
                            limit,
                            label,
                            task,
                            state,
                            len(single),
                            len(both),
                            *compare(ref[task, state][1], before, pairs),
                            len(before - pairs),
                        )
                    )
                cost = read(marker(k, mode))["data"]["cost"]
                costs.append(
                    row(
                        limit,
                        label,
                        f"{sum(cost['buffers'].values()):,.1f}",
                        f"{cost['seconds']:.1f}",
                    )
                )
    if not rows:
        return []
    return [
        "### Can the student follow a changed exhibit name in identical evidence?",
        "",
        "The [name switch](ACTIVATIONS.md#can-the-student-follow-a-changed-exhibit-name-in-identical-evidence) changes only the requested exhibit for clean and distracted trials. Each pair requires two different months and opposite decisions. Reading supplies the relevant observation separately for each name. First requires the exact web request. Complete also requires the supported answer and minimal calls. Singles count individual successes, both orders requires both names in both orders, and all remaining columns count paired successes in one card order. Teacher is the 120B reference. Gained and lost compare retained reference pairs with the local cut. All lost includes any lost baseline pair.",
        "",
        "| Tokens | File | Task | Evidence | Singles /48 | Both orders /12 | Teacher /24 | Pairs /24 | Kept | Missed | Gained | Lost | All lost |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Runtime buffers and total batched inference time on the local GB10.",
        "",
        "| Tokens | File | MiB | Seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model")
    cli.add_argument("mode", choices=g.t.MODE, nargs="?", default="direct")
    opt = cli.parse_args()
    if opt.model == "teacher":
        from tool_names import run_session

        run_session(
            "teacher",
            {},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    elif opt.model == "check":
        asyncio.run(evaluate(None, opt.mode))
    else:
        run(opt.model, opt.mode)
