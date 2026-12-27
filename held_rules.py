"""Unaided rule-following with unseen tables and two equivalent interventions."""

import argparse
from functools import cache

import held_sources as h
import matched_positions as m
from inquiry import write
from skills_probe import digest
from width_study import read

N = 16
SEED = 5309317
ROOT = h.ROOT / "unaided"
e = h.e


@cache
def items():
    qs = m.make_cases(SEED, N, "second")
    if {q.prefix for q in m.cases()}.intersection(q.prefix for q in qs):
        raise ValueError("Repeated maps")
    for i in range(0, len(qs), 6):
        a, b, c, d, f, g = qs[i : i + 6]
        if a.gold != b.gold or b.gold != c.gold or d.gold == f.gold or f.gold != g.gold:
            raise ValueError("Invalid counterfactual")
    return qs


def marker(k, mode):
    return ROOT / k / (mode + ".json")


def config(k, mode):
    return {
        "model": e.rev.fingerprint(k),
        "mode": mode,
        "deadline": e.pr.MODES[mode],
        "inputs": digest((m.v.r.DIRECT, items())),
        "version": 1,
    }


async def evaluate(engine, mode, inputs=None):
    if inputs is not None:
        raise ValueError("Closed panel")
    rows = []
    for pos in range(0, len(items()), 24):
        batch = items()[pos : pos + 24]
        replies = engine.generate(
            [(m.v.r.DIRECT, q.prompt) for q in batch], e.pr.MODES[mode]
        )
        for q, (answer, n, done) in zip(batch, replies, strict=True):
            rows.append(
                {
                    "uid": q.uid,
                    "tokens": n,
                    "done": done,
                    "answer": answer.strip() if done else "",
                }
            )
        print("New rule panel", mode, len(rows), flush=True)
    return rows


def score(rows, mode):
    hits = []
    for q, r in zip(items(), rows, strict=True):
        if (
            r["uid"] != q.uid
            or not 0 <= r["tokens"] <= e.pr.MODES[mode]
            or not isinstance(r["done"], bool)
            or (not r["done"] and r["answer"])
        ):
            raise ValueError("Different rule attempt")
        hits.append(r["done"] and r["answer"] == q.gold)
    solves = {i // 6 for i in range(0, len(hits), 6) if all(hits[i : i + 6])}
    maps = {i // 18 for i in range(0, len(hits), 18) if all(hits[i : i + 18])}
    return sum(hits), solves, maps, sum(not r["done"] for r in rows)


def checked(k, mode):
    data = read(marker(k, mode))
    if data["config"] != config(k, mode) or data["digest"] != digest(data["rows"]):
        raise ValueError("Changed rule data")
    return score(data["rows"], mode)


def save(k, mode, rows, resources):
    score(rows, mode)
    write(
        marker(k, mode),
        {
            "rows": rows,
            "digest": digest(rows),
            "resources": resources,
            "config": config(k, mode),
        },
    )
    checked(k, mode)


async def teacher(engine, k, meta):
    if k != "teacher":
        raise ValueError("Teacher only")
    for mode in e.pr.MODES:
        if not marker(k, mode).is_file():
            save(k, mode, await evaluate(engine, mode), {})
        checked(k, mode)


def jobs():
    from campaign import Work

    cmd = (".local/research-tools/bin/python", "-u")
    yield Work(
        "freshrule-teacher",
        marker("teacher", "deliberating"),
        (*cmd, "held_rules.py", "teacher"),
        (h.marker("teacher", "deliberating"),),
    )
    for k in h.MODELS:
        if k == "teacher":
            continue
        for mode in e.pr.MODES:
            req = [h.marker(k, mode)]
            if mode == "deliberating":
                req.extend([marker("teacher", mode), marker(k, "direct")])
            yield Work(
                "freshrule-" + k + "-" + mode,
                marker(k, mode),
                (
                    "flock",
                    ".local/gpu.lock",
                    *cmd,
                    "memory_watch.py",
                    "held_rules.py",
                    k,
                    mode,
                ),
                tuple(req),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=h.MODELS)
    p.add_argument("mode", nargs="?", choices=e.pr.MODES)
    args = p.parse_args()
    if args.key == "teacher":
        from tool_names import run_session

        run_session(
            "teacher",
            {},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    elif args.mode is None:
        p.error("Choose a budget")
    else:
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
