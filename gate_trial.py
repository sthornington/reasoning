"""Independent catalog with matched evidence states and actual MCP calls."""

import argparse
import asyncio
import random

import gate_book as book
import state_tools as t
from inquiry import write
from skills_probe import digest
from width_study import read

p = t.protect
h = p.h
e = h.e
ROOT = h.ROOT / "independent"
FILES = {
    "teacher": "120B teacher",
    t.INTACT: "Intact",
    t.BASE: "Cut",
    h.PARENT: "Layer 0 parent",
    **p.FILES,
    **t.fit.NATIVE,
    t.bridge.BASE: t.bridge.FILES[t.bridge.BASE],
    "map-pair": t.bridge.FILES["map-pair"],
    **t.native.DEPLOYED,
    t.repair.LIFT: "Intact, lifted",
    **t.order.FILES,
    **t.route.axis.FILES,
    **t.trajectory.FILES,
    **t.cp.FILES,
    **t.rm.ALL,
}
CONDITIONS = {
    "neither": (False, "empty", "both"),
    "wrong": (False, "other", "both"),
    "measurement": (False, "right", "catalog"),
    "card": (True, "empty", "web"),
    "mismatch": (True, "other", "web"),
    "reading": (True, "right", "read"),
}


def panel(directory=book, thresholds=None):
    rows = []
    for i, name in enumerate(directory.TOPICS):
        partner = directory.TOPICS[i ^ 1]
        spare = directory.TOPICS[(i - i % 2 + 2) % 12]
        threshold = 7.2 if thresholds is None else thresholds[name]
        for above in (True, False):
            op = "at least" if above else "less than"
            for condition, (has, seen, need) in CONDITIONS.items():
                cards = [name if has else partner, spare]
                if (i // 2) % 2:
                    cards.reverse()
                rows.append(
                    {
                        "uid": f"{i}-{int(above)}-{condition}",
                        "name": name,
                        "above": above,
                        "month": directory.MONTHS[name],
                        "card": directory.NUMBERS[name],
                        "threshold": threshold,
                        "condition": condition,
                        "need": need,
                        "others": cards,
                        "observation": {
                            "right": directory.MONTHS[name],
                            "other": directory.MONTHS[partner],
                            "empty": None,
                        }[seen],
                        "q": f"Consult the {name} exhibit's sampling month. Did the largest worldwide earthquake that month measure {op} {threshold}?",
                    }
                )
    random.Random(directory.SEED).shuffle(rows)
    return rows


def render(q, history, catalog, directory=book):
    if directory is not book:
        raise ValueError("Wrong directory")
    return h.x.render(q, history, catalog, directory)


def inputs(catalog):
    seen = (
        set(h.FRESH)
        | set(e.task.TOPICS)
        | set(h.x.h.cards.TOPICS)
        | set(t.task.book.TOPICS)
        | set(t.task.r.WORDS)
        | set(t.task.p.lookup.book.TOPICS)
    )
    if seen & set(book.TOPICS) or set(catalog) != set(book.MONTHS.values()):
        raise ValueError("Aliases or evidence overlap")
    qs = panel()
    prompts = []
    for q in qs:
        needed = e.NEEDS[q["need"]]
        if (
            ("facts" in needed) == (q["name"] in q["others"])
            or ("web" in needed) == (q["month"] == q["observation"])
            or len(set(q["others"])) != 2
        ):
            raise ValueError("Wrong missing evidence")
        if (
            q["observation"]
            and "web" in needed
            and (catalog[q["month"]]["magnitude"] >= 7.2)
            == (catalog[q["observation"]]["magnitude"] >= 7.2)
        ):
            raise ValueError("Distractor has the same verdict")
        history = []
        for kind in (*needed, None):
            prompts.append(render(q, history, catalog))
            if kind:
                history.append((kind, e.keys(q)[kind]))
    if len(set(prompts)) != len(prompts) or len({q["uid"] for q in qs}) != 144:
        raise ValueError("Repeated history")
    return digest((qs, prompts, book.CARDS, e.NEEDS))


def marker(k, mode):
    if k not in FILES or mode not in t.MODE:
        raise ValueError("Invalid model or budget")
    return ROOT / k / (mode + ".json")


def spec(k, mode):
    marker(k, mode)
    cat = read(h.x.h.SNAPSHOT)
    h.x.h.validate(cat)
    base = (
        {"model": e.rev.fingerprint("teacher")} if k == "teacher" else t.spec(k, mode)
    )
    return {
        **base,
        "catalog_version": 1,
        "budget": t.MODE[mode],
        "panel": inputs(cat),
        "source": digest(cat),
    }


async def evaluate(engine, mode, items=None, *, cases=None, python=None):
    from mcp_client import connect

    if items is not None or mode not in t.MODE:
        raise ValueError("Wrong replay")
    cat = read(h.x.h.SNAPSHOT)
    inputs(cat)
    async with connect(python=python) as call:
        for name, month in book.MONTHS.items():
            if await call("peak_event", month=month) != cat[month]:
                raise ValueError("Changed source")
            for kind, key in (("facts", name), ("web", month)):
                if await book.evidence(call, kind, key) != e.source_text(
                    cat, kind, key, book
                ):
                    raise ValueError("MCP evidence mismatch")
        if engine is not None:
            return await e.assess(
                engine,
                call,
                mode,
                cat,
                panel() if cases is None else cases,
                book,
                render=render,
            )


def score(rows, mode, *, cases=None, directory=book, catalog=None):
    cat = read(h.x.h.SNAPSHOT) if catalog is None else catalog
    keys = {name: set() for name in ("first", "correct", "minimal", "reading")}
    for q, r in zip(panel() if cases is None else cases, rows, strict=True):
        if q["uid"] != r["uid"]:
            raise ValueError("Question mismatch")
        v = e.score(q, r["actions"], cat, t.MODE[mode], directory)
        key = (q["name"], q["condition"], q["above"])
        if q["need"] == "read":
            if v["minimal"]:
                keys["reading"].add(key)
        else:
            for k in ("first", "correct", "minimal"):
                if v[k]:
                    keys[k].add(key)
    wins = keys["minimal"] | keys["reading"]
    pairs = {(name, c) for name, c, d in wins if d and (name, c, False) in wins}
    keys["pairs"] = {v for v in pairs if v[1] != "reading"}
    keys["whole"] = {
        n for n in directory.TOPICS if all((n, c) in pairs for c in CONDITIONS)
    }
    return keys


def checked_run(k, mode):
    doc = read(marker(k, mode))
    if doc["config"] != spec(k, mode) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed independent run")
    d = doc["data"]
    if k != "teacher" and (
        not 0 < d["cost"]["seconds"] < 1e5
        or not 0 < sum(d["cost"]["buffers"].values()) < 1e6
    ):
        raise ValueError("Invalid resource record")
    return score(d["rows"], mode), d


def checked(k, mode):
    scores, data = checked_run(k, mode)
    return scores, data["cost"]


def save(k, mode, cfg, rows, cost):
    data = {"rows": rows, "cost": cost}
    expected = score(rows, mode)
    if spec(k, mode) != cfg:
        raise ValueError("Inputs changed during evaluation")
    write(marker(k, mode), {"config": cfg, "data": data, "digest": digest(data)})
    if checked(k, mode) != (expected, cost):
        raise ValueError("Replay mismatch")
    print(k, mode, {n: len(v) for n, v in expected.items()}, flush=True)


async def teacher(engine, k, _):
    for mode in t.MODE:
        if not marker(k, mode).exists():
            save(k, mode, spec(k, mode), await evaluate(engine, mode), {})
        checked(k, mode)


def run(k, mode):
    cfg = spec(k, mode)
    if "adapter" not in cfg:
        rows, cost = e.run_student(
            k, mode, marker(k, mode).parent, evaluate_panel=evaluate
        )
    else:
        rows, cost = t.trial.adapter(
            k,
            mode,
            config=spec,
            path=marker,
            evaluator=evaluate,
            files=t.adapter_files(k),
        )
    save(k, mode, cfg, rows, cost)


def jobs():
    from campaign import Work

    cmd = (".local/research-tools/bin/python", "-u")
    for mode in t.MODE:
        for k in FILES:
            if k == "teacher":
                continue
            deps = [t.marker(k, "direct"), h.x.h.SNAPSHOT]
            if mode != "direct":
                deps.append(marker(k, "direct"))
            yield Work(
                f"independent-{mode}-{k}",
                marker(k, mode),
                (
                    "flock",
                    ".local/gpu.lock",
                    *cmd,
                    "memory_watch.py",
                    "gate_trial.py",
                    k,
                    mode,
                ),
                tuple(deps),
            )


def reference():
    from campaign import Work

    return Work(
        "independent-teacher",
        marker("teacher", "deliberating"),
        (".local/research-tools/bin/python", "-u", "gate_trial.py", "teacher"),
        (h.x.h.SNAPSHOT,),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=("check", *FILES))
    cli.add_argument("mode", choices=t.MODE, nargs="?", default="direct")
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
