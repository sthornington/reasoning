"""Let deployed models decide which calls to make when only the month changes."""

import argparse
import random

import next_lookup as x
import pair_catalog as book
from inquiry import write
from skills_probe import digest
from width_study import read

h, e = x.h, x.e
ROOT = x.ROOT / "independent"
FILES = {
    "teacher": "120B",
    x.f.SOURCE: "2.69B parent",
    x.DONOR: "2.69B donor",
    x.SOURCE: "2.08B before",
    **x.FILES,
}
LONG_ONLY = {"fold-protect": "1.71B protected", "name-fresh": "1.71B new names"}
ROLES = (*x.CONDITIONS, "reading")
SEED = 674135


def panel():
    qs = x.questions(book, "free")
    controls = [
        {
            **q,
            "uid": q["uid"].replace("present", "reading"),
            "need": "read",
            "condition": "reading",
        }
        for q in qs
        if q["condition"] == "present"
    ]
    rows = qs + controls
    random.Random(SEED).shuffle(rows)
    return rows


def render(q, history, catalog, directory=book):
    if directory is not book:
        raise ValueError("Wrong tool catalog")
    if q["condition"] == "reading":
        card = e.source_text(catalog, "facts", q["name"], book)
        q = {**q, "q": q["q"] + "\n" + card}
    return x.render(q, history, catalog, book)


def design(catalog):
    qs = panel()
    inputs = []
    for q in qs:
        name = q["name"]
        if (
            name in q["others"]
            or len(set(q["others"])) != 2
            or (q["month"] == q["observation"]) != (q["need"] in ("catalog", "read"))
            or (q["observation"] is None) != (q["condition"] == "absent")
            or q["month"] != book.MONTHS[name]
            or q["card"] != book.NUMBERS[name]
        ):
            raise ValueError("Bad evidence pairing")
        history = []
        for step in (*e.NEEDS[q["need"]], None):
            inputs.append(render(q, history, catalog))
            if step:
                history.append((step, e.keys(q)[step]))
    if (
        len({q["uid"] for q in qs}) != 96
        or len(set(inputs)) != 216
        or set(book.TOPICS) & (set(e.task.TOPICS) | set(h.cards.TOPICS))
    ):
        raise ValueError("Unbalanced or repeated trials")
    return digest((qs, inputs, e.NEEDS, book.CARDS))


async def evaluate(engine, mode, items=None):
    from mcp_client import connect

    if mode not in e.pr.MODES or items is not None:
        raise ValueError("Unregistered trial")
    catalog = read(h.SNAPSHOT)
    h.validate(catalog)
    design(catalog)
    async with connect() as call:
        for name in book.TOPICS:
            month = book.MONTHS[name]
            if await call("peak_event", month=month) != catalog[month]:
                raise ValueError("Changed public record")
            for kind, key in (("facts", name), ("web", month)):
                if await book.evidence(call, kind, key) != e.source_text(
                    catalog, kind, key, book
                ):
                    raise ValueError("Catalog mismatch")
        if engine is not None:
            return await e.assess(
                engine, call, mode, catalog, panel(), book, render=render
            )


def score(rows, catalog, mode):
    results = {
        r: {
            "first": 0,
            "early": 0,
            "extra": 0,
            "cut": 0,
            "wins": set(),
            "decoy": 0,
            "immediate": 0,
            "sufficient": 0,
            "grounded": 0,
        }
        for r in ROLES
    }
    for q, row in zip(panel(), rows, strict=True):
        if row["uid"] != q["uid"]:
            raise ValueError("Reordered trial")
        actions = row["actions"]
        sc = e.score(q, actions, catalog, e.pr.MODES[mode], book)
        group = results[q["condition"]]
        group["first"] += int(sc["first"])
        kind, key, _ = actions[0]
        group["decoy"] += int(
            kind == "web" and key in {book.MONTHS[n] for n in q["others"]}
        )
        group["immediate"] += int(kind == "answer")
        group["sufficient"] += int(sc["sufficient"])
        group["grounded"] += int(sc["correct"])
        group["cut"] += int(sc["cut"])
        group["extra"] += int(sc["lookups"] > len(e.NEEDS[q["need"]]))
        group["early"] += int(
            q["need"] == "both" and sc["first"] and actions[1][0] == "answer"
        )
        if sc["minimal"]:
            group["wins"].add((q["name"], q["above"]))
    return results


def marker(k, mode):
    return ROOT / k / (mode + ".json")


def spec(k, mode):
    catalog = read(h.SNAPSHOT)
    return {
        "version": 1,
        "model": e.rev.fingerprint(k),
        "inputs": design(catalog),
        "sources": h.validate(catalog),
        "mode": mode,
        "limit": e.pr.MODES[mode],
    }


def checked(k, mode):
    run = read(marker(k, mode))
    if run["spec"] != spec(k, mode) or digest(run["rows"]) != run["digest"]:
        raise ValueError("Unverified independent result")
    return score(run["rows"], read(h.SNAPSHOT), mode)


def save(k, mode, rows, resources):
    stats = score(rows, read(h.SNAPSHOT), mode)
    write(
        marker(k, mode),
        {
            "spec": spec(k, mode),
            "rows": rows,
            "digest": digest(rows),
            "resources": resources,
        },
    )
    if checked(k, mode) != stats:
        raise ValueError("Different scores on replay")
    print(k, mode, [len(sc["wins"]) for sc in stats.values()], flush=True)


async def teacher(engine, k, meta):
    if k != "teacher":
        raise ValueError("Wrong engine")
    mode = meta["mode"]
    save(k, mode, await evaluate(engine, mode), {})


def jobs(mode):
    from campaign import Work

    keys = list(FILES)
    if mode == "deliberating":
        keys.extend(LONG_ONLY)
    for k in keys:
        cmd = (".local/research-tools/bin/python", "-u")
        needs = [h.SNAPSHOT, h.marker(k, "direct")]
        if k != "teacher":
            cmd = ("flock", ".local/gpu.lock", *cmd, "memory_watch.py")
        if k in LONG_ONLY:
            import projection_fold as p

            needs = [h.SNAPSHOT, marker("teacher", mode), p.marker(k)]
        elif mode == "deliberating":
            needs.append(marker(k, "direct"))
        yield Work(
            "continue-" + k + "-" + mode,
            marker(k, mode),
            (*cmd, "lookup_trial.py", k, mode),
            tuple(needs),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=(*FILES, *LONG_ONLY, "inputs"))
    parser.add_argument("mode", choices=e.pr.MODES)
    args = parser.parse_args()
    k, mode = args.key, args.mode
    if k == "inputs":
        import asyncio

        asyncio.run(evaluate(None, mode))
    elif k == "teacher":
        from tool_names import run_session

        run_session(
            k,
            {"mode": mode},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    else:
        save(
            k,
            mode,
            *e.run_student(k, mode, marker(k, mode).parent, evaluate_panel=evaluate),
        )
