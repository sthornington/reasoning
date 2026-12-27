"""Fresh catalog, unseen USGS records, and a fixed selection of deployed files."""

import argparse
import asyncio
import math

import evidence_choice as e
import held_catalog as cards
import source_order as order
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = e.BASE / "new-records"
SNAPSHOT = ROOT / "verified-sources.json"
LEAD = "layout-q3-other"
ALT = "layout-selected"
MODELS = {
    "teacher": "120B teacher",
    e.TRAINED: "Trained Q4",
    LEAD: "Q3 selected nineteen",
    "distilled-plain": "Q3 original order",
    e.SORTED: "Q3 sort all",
    "layout-draw-a": "Q3 random nineteen A",
    "layout-draw-b": "Q3 random nineteen B",
    ALT: "Mixed sort seven",
}
assert set(order.RANDOM) <= MODELS.keys()


def questions():
    return [
        {
            "uid": f"{need}-{i}-{j}",
            "need": need,
            "name": name,
            "month": cards.MONTHS[name],
            "card": cards.NUMBERS[name],
            "above": j == 0,
            "q": f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {cond} 7.0?",
        }
        for need in e.NEEDS
        for i, name in enumerate(cards.TOPICS)
        for j, cond in enumerate(("at least", "less than"))
    ]


def validate(catalog):
    original = read(e.SNAPSHOT)
    if (
        set(cards.TOPICS) & set(e.task.TOPICS)
        or set(catalog) != set(cards.MONTHS.values())
        or set(catalog) & set(original)
        or len(catalog) != 12
        or len({v["id"] for v in catalog.values()}) != 12
        or {v["id"] for v in catalog.values()} & {v["id"] for v in original.values()}
        or len(set(cards.NUMBERS.values())) != 12
        or set(cards.NUMBERS.values()) & {q["card"] for q in e.questions()}
    ):
        raise ValueError("Overlapping or incomplete evidence")
    for key, rec in catalog.items():
        if not (
            rec["month"] == key
            and rec["id"]
            and rec["as_of"]
            and rec["url"].startswith("https://earthquake.usgs.gov/")
            and math.isfinite(rec["magnitude"])
        ):
            raise ValueError("Incomplete reference")
    return digest([cards.CARDS, catalog])


async def evaluate(engine, mode, items=None):
    if items is not None:
        raise ValueError("Fixed test only")
    return await evaluate_questions(engine, mode, questions())


async def evaluate_questions(engine, mode, panel):
    from mcp_client import connect

    async with connect() as call:
        catalog = {
            key: await call("peak_event", month=key) for key in cards.MONTHS.values()
        }
        validate(catalog)
        for name in cards.TOPICS:
            if await cards.evidence(call, "facts", name) != e.source_text(
                catalog, "facts", name, cards
            ):
                raise ValueError("Changed catalog")
        if SNAPSHOT.exists():
            if read(SNAPSHOT) != catalog:
                raise ValueError("Observation drift")
        elif engine is None:
            write(SNAPSHOT, catalog)
        else:
            raise ValueError("Freeze independent evidence first")
        if engine is not None:
            return await e.assess(engine, call, mode, catalog, panel, cards)


def marker(k, mode):
    return ROOT / k / (mode + ".json")


def config(k, mode):
    return {
        "model": e.rev.fingerprint(k),
        "budget": e.pr.MODES[mode],
        "mode": mode,
        "spec": digest((questions(), e.SYSTEM, e.NEEDS)),
        "evidence": validate(read(SNAPSHOT)),
        "version": 1,
    }


def score_rows(rows, mode):
    catalog = read(SNAPSHOT)
    result = []
    for q, r in zip(questions(), rows, strict=True):
        if r["uid"] != q["uid"]:
            raise ValueError("Unpaired observation")
        result.append(e.score(q, r["actions"], catalog, e.pr.MODES[mode], cards))
    return result


def checked(k, mode):
    data = read(marker(k, mode))
    if data["config"] != config(k, mode) or data["digest"] != digest(data["rows"]):
        raise ValueError("Mismatched evidence run")
    return score_rows(data["rows"], mode)


def save(k, mode, rows, use):
    score_rows(rows, mode)
    write(
        marker(k, mode),
        {
            "config": config(k, mode),
            "rows": rows,
            "digest": digest(rows),
            "resources": use,
        },
    )
    checked(k, mode)


async def teacher(engine, k, meta):
    if k != "teacher":
        raise ValueError("Separate teacher required")
    for mode in e.pr.MODES:
        if not marker(k, mode).exists():
            save(k, mode, await evaluate(engine, mode), {})
        checked(k, mode)


def jobs():
    from campaign import Work

    cmd = (".local/research-tools/bin/python", "-u")
    yield Work(
        "records-inputs", SNAPSHOT, (*cmd, "held_sources.py", "inputs"), (e.SNAPSHOT,)
    )
    yield Work(
        "records-build",
        order.RANDOM_DONE,
        ("./run-source-order", "--random"),
        (order.CONTROL_DONE,),
    )
    for mode in e.pr.MODES:
        for k in MODELS:
            if k == "teacher":
                continue
            req = [SNAPSHOT, e.rev.student_file(k).with_suffix(".json")]
            if k in order.RANDOM:
                req.append(order.RANDOM_DONE)
            if mode == "deliberating":
                req.extend([marker("teacher", mode), marker(k, "direct")])
            yield Work(
                "records-" + k + "-" + mode,
                marker(k, mode),
                (
                    "flock",
                    ".local/gpu.lock",
                    *cmd,
                    "memory_watch.py",
                    "held_sources.py",
                    k,
                    mode,
                ),
                tuple(req),
            )
    yield Work(
        "records-teacher",
        marker("teacher", "deliberating"),
        (*cmd, "held_sources.py", "teacher"),
        (SNAPSHOT, e.marker("teacher", "deliberating")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=("inputs", *MODELS))
    p.add_argument("mode", nargs="?", choices=e.pr.MODES)
    args = p.parse_args()
    if args.key == "inputs":
        asyncio.run(evaluate(None, None))
    elif args.key == "teacher":
        from tool_names import run_session

        run_session(
            "teacher",
            {},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    else:
        if not args.mode:
            p.error("Choose an answer deadline")
        save(
            args.key,
            args.mode,
            *e.run_student(
                args.key,
                args.mode,
                marker(args.key, args.mode).parent,
                evaluate_panel=evaluate,
            ),
        )
