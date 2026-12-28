"""Replay different lengths of the same privately generated work at the first action."""

import argparse
import time
from collections import Counter

import gate_boundary as b
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

g, policy = b.g, b.policy
STEPS = ("empty", "first4", "first16", "last4", "reverse", "full", "bare", "repeat")


def marker(k, mode=b.MODE):
    return b.marker(k, mode).with_name("first-prefix.json")


def config(k, mode=b.MODE):
    return {**b.config(k, mode), "replay": 1, "cache": False, "steps": list(STEPS)}


def variant(work, step):
    if step not in STEPS:
        raise ValueError("Unknown replay")
    kept = {
        "empty": [],
        "first4": work[:4],
        "first16": work[:16],
        "last4": work[-4:],
        "reverse": work[::-1],
    }.get(step, work)
    return kept + (policy.END[:1] if step == "bare" else policy.END)


def replies(engine, ids, budget):
    start = time.monotonic()
    result = engine.complete(ids, budget, cache_prompt=False)
    if len(result) != len(ids):
        raise ValueError("Incomplete first turns")
    decoded = [engine.decode(r, budget) for r in result]
    engine.calls.append(
        [len(result), sum(len(r["tokens"]) for r in result), time.monotonic() - start]
    )
    return decoded, result


async def evaluate(engine, mode):
    if mode != b.MODE or engine.advice != g.e.guidance():
        raise ValueError("Changed instructions")
    cat = read(g.h.x.h.SNAPSHOT)
    g.inputs(cat)
    questions = g.panel()
    long = engine.engine
    direct = g.e.pr.Portable(long.client, long.slots, "direct")
    prompts = []
    for q in questions:
        sys, user = g.render(q, [], cat)
        seq = long.client.tokens(sys + engine.advice, user)
        if seq[-4:] != [34, *policy.END] or len(seq) + policy.BUDGET >= g.e.pr.CONTEXT:
            raise ValueError("Unexpected opening")
        prompts.append(seq[:-3])
    actions = {k: [] for k in STEPS}
    lengths = []
    for start in range(0, len(prompts), long.slots):
        current = prompts[start : start + long.slots]
        _, raw = replies(long, current, policy.CAP)
        work = [b.split(r["tokens"])[0] for r in raw]
        lengths.extend(map(len, work))
        for step in STEPS:
            ids = [p + variant(w, step) for p, w in zip(current, work, strict=True)]
            decoded, _ = replies(direct, ids, policy.LIMIT)
            actions[step].extend(
                [*g.e.parse(text, done, g.book), n + int(done)]
                for text, n, done in decoded
            )
        print("Matched", len(lengths), flush=True)
    long.calls.extend(direct.calls)
    return {
        "uids": [q["uid"] for q in questions],
        "lengths": lengths,
        "actions": actions,
    }


def measure(rows):
    cat = read(g.h.x.h.SNAPSHOT)
    passed, reading = set(), set()
    counts = Counter()
    for q, (kind, key, n) in zip(g.panel(), rows, strict=True):
        if (
            kind not in ("answer", "web", "facts", "invalid", "cutoff")
            or not 1 <= n <= policy.LIMIT
            or (kind == "web" and key not in cat)
            or (kind == "facts" and key not in g.book.TOPICS)
            or (kind == "answer" and g.e.parse(key, True, g.book) != [kind, key])
        ):
            raise ValueError("Invalid first action")
        if q["need"] == "read":
            if (
                kind == "answer"
                and g.e.score(q, [[kind, key, n]], cat, policy.LIMIT, g.book)["minimal"]
            ):
                reading.add(q["uid"])
            continue
        counts[kind] += 1
        source = g.e.NEEDS[q["need"]][0]
        if kind == source and key == g.e.keys(q)[source]:
            passed.add(q["uid"])
    return passed, reading, counts


def validate(data):
    if (
        data["uids"] != [q["uid"] for q in g.panel()]
        or set(data["actions"]) != set(STEPS)
        or len(data["lengths"]) != len(data["uids"])
        or any(not 0 <= n <= policy.CAP for n in data["lengths"])
    ):
        raise ValueError("Mismatched prefixes")
    return {name: measure(rows) for name, rows in data["actions"].items()}


def checked(k):
    doc = read(marker(k))
    data = doc["data"]
    if doc["config"] != config(k) or doc["digest"] != digest(data):
        raise ValueError("Changed first action trial")
    return data, validate(data)


def run(k):
    cfg = config(k)
    data, cost = g.t.trial.adapter(
        k,
        b.MODE,
        config=config,
        path=marker,
        evaluator=evaluate,
        files=g.t.adapter_files(k),
    )
    data["cost"] = cost
    scores = validate(data)
    if config(k) != cfg:
        raise ValueError("Changed replay")
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    print({n: len(vals[0]) for n, vals in scores.items()}, flush=True)


def jobs():
    from campaign import Work

    for k in b.prior.FILES:
        yield Work(
            "first-prefix-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "gate_prefix.py",
                k,
            ),
            (b.marker(k),),
        )


def subsets(data, scores):
    rows = []
    for label, source, min_length in (
        ("Card", "facts", 0),
        ("Measurement", "web", 0),
        ("More than sixteen tokens", None, 17),
    ):
        subset = {
            q["uid"]
            for q, n in zip(g.panel(), data["lengths"], strict=True)
            if q["need"] != "read"
            and n >= min_length
            and (source is None or g.e.NEEDS[q["need"]][0] == source)
        }
        rows.append(
            [
                label,
                len(subset),
                *(
                    len(subset & scores[stage][0])
                    for stage in ("empty", "first4", "first16", "full", "reverse")
                ),
            ]
        )
    return rows


def report():
    lines, groups = [], []
    names = (
        "None",
        "First four",
        "First sixteen",
        "Last four",
        "Reversed",
        "All",
        "All, no label",
        "All repeated",
    )
    for k in b.prior.FILES:
        if not marker(k).exists():
            continue
        data, scores = checked(k)
        groups.extend(row(g.FILES[k], *r) for r in subsets(data, scores))
        base = scores["empty"][0]
        for name, label in zip(STEPS, names, strict=True):
            right, reading, counts = scores[name]
            same = sum(
                x == y
                for x, y in zip(
                    data["actions"][name], data["actions"]["full"], strict=True
                )
            )
            lines.append(
                row(
                    g.FILES[k],
                    label,
                    counts["facts"],
                    counts["web"],
                    counts["answer"],
                    len(right),
                    len(base - right),
                    len(right - base),
                    len(reading),
                    same,
                )
            )
    if not lines:
        return []
    return [
        "### How much generated work changes the first search?",
        "",
        "Each request uses [one fixed work sequence](ACTIVATIONS.md#how-early-does-the-first-action-change) for every comparison, with cache reuse disabled. The first three columns count actions on the 120 tasks needing a lookup. Right requires the correct source and argument. Lost and gained compare with no work. Reading requires a supported answer on 24 separate controls. Same compares the parsed command, argument and token count with the full sequence across 144 requests. No tool is executed in this first-action diagnostic.",
        "",
        "| File | Work kept | Card | Web | Answer | Right | Lost | Gained | Reading | Same /144 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "The next table separates the required first source. Each entry requires both the right source and its exact argument. The last row for each student restricts the comparison to questions where the student produced more than sixteen work tokens. It excludes cases where keeping sixteen tokens already retained the full sequence. These subsets depend on model behavior and differ between students.",
        "",
        "| File | Subset | Tasks | None | First four | First sixteen | All | Reversed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *groups,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=b.prior.FILES)
    run(parser.parse_args().key)
