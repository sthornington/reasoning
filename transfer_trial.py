"""Blind evaluation of changed bindings and both directions of comparison."""

import random

import renamed_paths as r
import transfer_catalog as book
from inquiry import write
from skills_probe import digest
from width_study import read

p, x, e = r.p, r.x, r.e
ROOT = r.ROOT / "transfer"
FILES = {
    "teacher": "120B teacher",
    x.DONOR: "2.69B donor",
    p.SOURCE: "2.08B before",
    r.SOURCE: "1.71B protected",
    "fold-fit-protect": "Earlier refit",
    **r.FILES,
}
LONG = ("teacher", p.SOURCE, r.SOURCE, *r.FITS)
SEED = 904631


def panel():
    qs = x.questions(book, "free")
    for q in qs:
        op = "at least" if q["above"] else "below"
        q["threshold"] = 7.2
        q["q"] = (
            f"Use the month assigned to the {q['name']} exhibit. Was the strongest earthquake worldwide in that month {op} magnitude 7.2?"
        )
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
    result = qs + controls
    random.Random(SEED).shuffle(result)
    return result


def render(q, history, catalog, directory=book):
    if directory is not book:
        raise ValueError("Wrong directory")
    if q["need"] == "read":
        q = {**q, "q": q["q"] + "\n" + e.source_text(catalog, "facts", q["name"], book)}
    return x.render(q, history, catalog, book)


def design(catalog):
    import swapped_catalog

    previous = (
        set(r.WORDS)
        | set(e.task.TOPICS)
        | set(x.h.cards.TOPICS)
        | set(p.lookup.book.TOPICS)
        | set(swapped_catalog.TOPICS)
    )
    if set(book.TOPICS) & previous or set(catalog) != set(book.MONTHS.values()):
        raise ValueError("Unexpected data overlap")
    qs = panel()
    prompts = []
    for q in qs:
        seen = q["observation"]
        if (
            (q["month"] == seen) != (q["need"] in ("catalog", "read"))
            or q["name"] in q["others"]
            or (seen is None) != (q["condition"] == "absent")
            or (
                q["condition"] == "other"
                and (catalog[seen]["magnitude"] >= q["threshold"])
                == (catalog[q["month"]]["magnitude"] >= q["threshold"])
            )
        ):
            raise ValueError("Unbalanced comparison")
        past = []
        for kind in (*e.NEEDS[q["need"]], None):
            prompts.append(render(q, past, catalog))
            if kind:
                past.append((kind, e.keys(q)[kind]))
    if len({q["uid"] for q in qs}) != 96 or len(set(prompts)) != 216:
        raise ValueError("Duplicate trial")
    return digest((qs, prompts, book.CARDS, e.NEEDS))


def marker(k, mode):
    if k not in FILES or mode not in e.pr.MODES:
        raise ValueError("Unknown subject or mode")
    return ROOT / k / (mode + ".json")


def config(k, mode):
    cat = read(x.h.SNAPSHOT)
    x.h.validate(cat)
    return {
        "version": 1,
        "model": e.rev.fingerprint(k),
        "mode": mode,
        "limit": e.pr.MODES[mode],
        "prompts": design(cat),
        "sources": digest(cat),
    }


async def evaluate(engine, mode, items=None):
    from mcp_client import connect

    if items is not None or mode not in e.pr.MODES:
        raise ValueError("Unexpected request")
    cat = read(x.h.SNAPSHOT)
    x.h.validate(cat)
    design(cat)
    async with connect() as call:
        for name in book.TOPICS:
            month = book.MONTHS[name]
            if await call("peak_event", month=month) != cat[month]:
                raise ValueError("Observation drift")
            for kind, key in (("facts", name), ("web", month)):
                if await book.evidence(call, kind, key) != e.source_text(
                    cat, kind, key, book
                ):
                    raise ValueError("Tool mismatch")
        if engine is not None:
            return await e.assess(engine, call, mode, cat, panel(), book, render=render)


def score(rows, mode, cat, *, keep_reading=False):
    won = set()
    first = 0
    grounded = 0
    for q, v in zip(panel(), rows, strict=True):
        if v["uid"] != q["uid"]:
            raise ValueError("Misaligned request")
        facts = e.score(q, v["actions"], cat, e.pr.MODES[mode], book)
        if facts["minimal"]:
            won.add((q["name"], q["condition"], q["above"]))
        if q["need"] != "read":
            first += int(facts["first"])
            grounded += int(facts["correct"])
    use = {t for t in won if t[1] != "reading"}
    pairs = {(k, c) for k, c, side in use if side and (k, c, False) in use}
    return {
        "first": first,
        "grounded": grounded,
        "tools": use,
        "pairs": pairs,
        "read": len(won - use),
        **({"reading": won - use} if keep_reading else {}),
        "all": sum(all((k, c) in pairs for c in x.CONDITIONS) for k in book.TOPICS),
    }


def checked(k, mode, *, keep_reading=False):
    data = read(marker(k, mode))
    if data["config"] != config(k, mode) or digest(data["rows"]) != data["digest"]:
        raise ValueError("Changed validation")
    return score(data["rows"], mode, read(x.h.SNAPSHOT), keep_reading=keep_reading)


def save(k, mode, rows, resources):
    expected = score(rows, mode, read(x.h.SNAPSHOT))
    write(
        marker(k, mode),
        {
            "config": config(k, mode),
            "rows": rows,
            "digest": digest(rows),
            "resources": resources,
        },
    )
    if checked(k, mode) != expected:
        raise ValueError("Failed replay")
    print(
        k,
        mode,
        len(expected["tools"]),
        len(expected["pairs"]),
        expected["read"],
        flush=True,
    )


async def teacher(engine, k, meta):
    import criterion_trial as criteria
    import position_choice as position
    import venue_trial

    if not position.marker(k).exists():
        position.save(k, await position.evaluate(engine, position.MODE), {})
    position.checked(k)
    await venue_trial.teacher(engine, k)
    await criteria.teacher(engine, k, meta)
    for mode in e.pr.MODES:
        if not marker(k, mode).exists():
            save(k, mode, await evaluate(engine, mode), {})
        checked(k, mode)


def jobs():
    from campaign import Work

    cmd = (".local/research-tools/bin/python", "-u")
    yield Work(
        "transfer-new-teacher",
        marker("teacher", "deliberating"),
        (*cmd, "transfer_trial.py", "teacher"),
        (x.h.SNAPSHOT, r.DONE),
    )
    for mode in e.pr.MODES:
        for k in FILES:
            if k == "teacher" or (mode == "deliberating" and k not in LONG):
                continue
            # These independent controls use frozen prompts and require no teacher replies.
            if mode == "direct" and k in (p.SOURCE, r.SOURCE, "name-fresh"):
                needs = [r.DONE, x.h.SNAPSHOT]
            else:
                needs = [marker("teacher", mode), r.DONE]
            if mode == "deliberating":
                needs.append(marker(k, "direct"))
            yield Work(
                "transfer-new-" + mode + "-" + k,
                marker(k, mode),
                (
                    "flock",
                    ".local/gpu.lock",
                    *cmd,
                    "memory_watch.py",
                    "transfer_trial.py",
                    k,
                    mode,
                ),
                tuple(needs),
            )


if __name__ == "__main__":
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=("check", *FILES))
    parser.add_argument("mode", choices=e.pr.MODES, nargs="?", default="direct")
    a = parser.parse_args()
    if a.key == "teacher":
        from tool_names import run_session

        run_session(
            a.key,
            {},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    elif a.key == "check":
        asyncio.run(evaluate(None, a.mode))
    else:
        save(
            a.key,
            a.mode,
            *e.run_student(
                a.key, a.mode, marker(a.key, a.mode).parent, evaluate_panel=evaluate
            ),
        )
