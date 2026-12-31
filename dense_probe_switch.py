"""Matched observation decisions under a two-cell intervention, without fitting."""

import math
import random
import subprocess
import sys
import time
from collections import Counter
from itertools import permutations, product
from pathlib import Path

import dense_one_probe as p
import dense_probe_limit as limit
from binding_portable import checksum
from skills_probe import digest

e = p.e
ROOT = p.ROOT / "switch"
SEED = 1912307
MOVE, HOLD = ROLES = ("change", "stay")
N = 6
CAPS = (24, 2048)


def answer(rows, goal):
    values = {}
    for j, label in enumerate(p.LABELS, start=2):
        bins = [[r[goal] for r in rows if r[j] == v] for v in range(4)]
        if any(len(b) != 2 for b in bins):
            raise ValueError("Unbalanced echo")
        values[label] = sum(a == b for a, b in bins)
    if (
        len(set(rows)) != 8
        or Counter(r[:2] for r in rows) != dict.fromkeys(product((0, 1), repeat=2), 2)
        or list(values.values()).count(4) != 1
    ):
        raise ValueError("Invalid information game")
    return max(values, key=values.get), sorted(values.values())


def groups(seed=SEED):
    rng = random.Random(seed)
    assignments = list(permutations(p.LABELS))
    rng.shuffle(assignments)
    # For each possible fixed action, vary X once and Y once.
    changing = {k: rng.randrange(2) for k in p.LABELS}
    for first, second, fixed in assignments:
        goal = changing[fixed]
        changing[fixed] ^= 1
        y0, i0 = rng.randrange(2), rng.randrange(2)
        echo = {k: rng.sample(range(4), 4) for k in p.LABELS}
        states = list(product((0, 1), repeat=3))
        rng.shuffle(states)
        cases = {}
        for variant, negate in product((0, 1), repeat=2):
            rows = []
            for x, y, i in states:
                other = x ^ int((y, i) == (y0, i0))
                codes = {first: 2 * x + i, second: 2 * other + i, fixed: 2 * y + i}
                bits = ((other if variant else x) ^ negate, y ^ negate)
                rows.append(
                    (bits if not goal else bits[::-1])
                    + tuple(echo[k][codes[k]] for k in p.LABELS)
                )
            if answer(rows, goal) != ((second if variant else first), [0, 2, 4]):
                raise ValueError("Wrong change")
            if answer(rows, goal ^ 1) != (fixed, [0, 0, 4]):
                raise ValueError("Wrong control")
            cases[variant, negate] = rows
        yield goal, cases


def tasks(seed=SEED):
    items = []
    for j, (goal, cases) in enumerate(groups(seed)):
        for (variant, negate), rows in cases.items():
            table = "X Y A B C\n" + "\n".join(" ".join(map(str, r)) for r in rows)
            for g, role in ((goal, MOVE), (1 - goal, HOLD)):
                question = (
                    f"{table}\nRequested bit: {p.GOALS[g]}. Which probe guarantees you "
                    "will know the bit after any echo? Reply with A, B or C only."
                )
                key = (j, role, variant, negate)
                items.append((key, (p.SYSTEM, question), answer(rows, g)[0]))
    requests = {pair for _, pair, _ in items}
    if len(requests) != 8 * N or requests.intersection(q for _, q, _ in p.tasks(16)):
        raise ValueError("Repeated or overlapping boards")
    random.Random(seed + 1).shuffle(items)
    return items


def assess(items, rec, cap):
    gold = {key: value for key, _, value in items}
    if (
        set(gold) != set(product(range(N), ROLES, range(2), range(2)))
        or len(items) != 8 * N
    ):
        raise ValueError("Incomplete intervention")
    picks = {}
    expired = 0
    for (key, _, _), (text, n, done) in zip(items, rec["rows"], strict=True):
        if (
            type(done) is not bool
            or not isinstance(text, str)
            or type(n) is not int
            or not 0 < n <= cap
            or (not done and (n != cap or text))
        ):
            raise ValueError("Invalid reply")
        picks[key] = p.decode(text, "open") if done else ""
        expired += int(not done)
    if not 0 < rec["seconds"] < math.inf or rec["tokens"] != sum(
        r[1] for r in rec["rows"]
    ):
        raise ValueError("Invalid costs")
    hits = {k for k in picks if picks[k] == gold[k]}
    pairs = {role: set() for role in ROLES}
    changed = Counter()
    for j, role, neg in product(range(N), ROLES, range(2)):
        a, b = ((j, role, side, neg) for side in (0, 1))
        if a in hits and b in hits:
            pairs[role].add((j, neg))
        if picks[a] and picks[b] and picks[a] != picks[b]:
            changed[role] += 1
    both = pairs[MOVE] & pairs[HOLD]
    groups_ok = {j for j in range(N) if {(j, 0), (j, 1)} <= both}
    return {
        "hits": hits,
        "both": both,
        "complete": groups_ok,
        "pairs": pairs,
        "changed": changed,
        "timeout": expired,
        "malformed": sum(not value for value in picks.values()) - expired,
    }


def marker(arm):
    if arm not in p.ARMS:
        raise ValueError("Unknown role")
    return ROOT / (arm + ".json")


def config(arm):
    cfg = {
        **p.config(arm),
        "study": checksum(Path(__file__)),
        "tasks": digest(tasks()),
    }
    if arm == p.TEACHER:
        cfg.pop("budget")
        cfg.update(context=3072, limits=list(CAPS), mode="direct and deliberate")
    return cfg


def validate(arm, doc):
    items = tasks()
    teacher = arm == p.TEACHER
    limits = {str(cap): cap for cap in CAPS} if teacher else dict.fromkeys(e.ORDERS, 24)
    trials = doc["trials"]
    if set(trials) != set(limits):
        raise ValueError("Incomplete trials")
    if not teacher:
        buffers = doc["buffers"]
        if (
            set(buffers) != {"model", "adapter", "KV", "compute"}
            or any(not 0 < v < math.inf for v in buffers.values())
            or any(v["rows"] != trials["first"]["rows"] for v in trials.values())
        ):
            raise ValueError("Deployment or replay changed")
    return {key: assess(items, trials[key], limit) for key, limit in limits.items()}


def checked(arm, path=None):
    cfg = config(arm)
    doc = p.c.load(path or marker(arm), cfg)
    return cfg, doc, validate(arm, doc)


def student(arm, requests):
    log = marker(arm).with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(e.EXE), *map(str, p.u.paths(arm))],
            env=e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            runner = e.Engine(proc, "0\n")
            runs = {}
            for order in e.ORDERS:
                model = e.Policy(runner, e.STATIC, order)
                replies = model.generate(requests, 24)
                runs[order] = p.trial(replies, model.seconds)
            runner.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Runner failed on shutdown")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong deployment")
    return {"trials": runs, "buffers": e.t.p.budgets(text, e.t.b.DUAL, adapter=True)}


def teach(cfg, requests, model=None):
    if model is None:
        from teach_large import LargeTeacher

        model = LargeTeacher(context=cfg["context"], memory_fraction=0.695)
    runs = {}
    for cap in CAPS:
        model.thinking = cap > 24
        replies = []
        start = time.perf_counter()
        for j in range(0, len(requests), cfg["batch"]):
            batch = requests[j : j + cfg["batch"]]
            out = model.generate(batch, cap)
            if len(out) != len(batch):
                raise ValueError("Incomplete generation")
            replies.extend(out)
        runs[str(cap)] = p.trial(replies, time.perf_counter() - start)
        print("Verified reply count", len(replies), cap, flush=True)
    return {"trials": runs}


def run(arm):
    dst = marker(arm)
    if dst.is_file():
        return checked(arm)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(arm)
    queries = [q[1] for q in tasks()]
    doc = teach(cfg, queries) if arm == p.TEACHER else student(arm, queries)
    scores = validate(arm, doc)
    p.c.save(dst, cfg, doc, lambda file: checked(arm, file))
    print(
        "Complete", arm, {k: len(v["complete"]) for k, v in scores.items()}, flush=True
    )


def jobs():
    from campaign import Work

    for arm, prior in zip(p.ARMS, p.jobs(), strict=True):
        deps = [p.marker(arm)]
        if arm == p.TEACHER:
            deps.extend((limit.DONE, *[marker(k) for k in p.ARMS[:2]]))
        yield Work(
            "probe-switch-" + arm,
            marker(arm),
            (*prior.command[:-2], "dense_probe_switch.py", arm),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
