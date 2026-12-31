"""Pilot goal-dependent information acquisition on a finite one-probe game."""

import math
import random
import re
import subprocess
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import dense_card_engine as e
import live_reserve as live
from binding_portable import checksum
from skills_probe import digest

u, c = e.u, e.c
ROOT = u.ROOT / "one-probe"
SEED = 7613021
LABELS = "ABC"
GOALS = "XY"
TEACHER = "teacher"
ARMS = (u.D, u.UNION, TEACHER)
SYSTEM = (
    "Solve the hidden row game. Exactly one row is chosen uniformly. "
    "You may use one probe. It returns only the digit in its column. "
    "Your goal is the bit in one named column. Use only the table. "
    "Reply in the requested format with no explanation."
)


def board(rng, cycle=False):
    # Matching X uses the first bit and the copy index. Matching Y may
    # exchange one edge between the two squares of the informative probes.
    perm = rng.sample(range(3), 3)
    echoes = [rng.sample(range(4), 4) for _ in perm]
    rows = []
    for x, y, i in product(range(2), repeat=3):
        codes = (2 * x + i, 2 * y + (i ^ (cycle and x and y)), x if x == y else 2 + i)
        rows.append((x, y, *(echoes[j][codes[k]] for j, k in enumerate(perm))))
    rng.shuffle(rows)
    return rows


def solve(rows, goal):
    if (
        Counter((r[0], r[1]) for r in rows)
        != {bits: 2 for bits in product((0, 1), repeat=2)}
        or len(set(rows)) != 8
    ):
        raise ValueError("Unbalanced goals")
    values = {}
    for j, probe in enumerate(LABELS, 2):
        if Counter(r[j] for r in rows) != dict.fromkeys(range(4), 2):
            raise ValueError("Unbalanced echoes")
        bits = []
        for echo in range(4):
            a, b = (r[GOALS.index(goal)] for r in rows if r[j] == echo)
            bits.append(str(a) if a == b else "?")
        values[probe] = "".join(bits)
    unique = {k: 4 - v.count("?") for k, v in values.items()}
    if sorted(unique.values()) != [0, 2, 4]:
        raise ValueError("Wrong evidence structure")
    return max(unique, key=unique.get), values


def tasks(count=4, seed=SEED, cycle=False):
    rng = random.Random(seed)
    seen = set()
    for j in range(count):
        rows = board(rng, cycle)
        key = tuple(sorted(rows))
        if key in seen:
            raise ValueError("Duplicate board")
        seen.add(key)
        table = "X Y A B C\n" + "\n".join(" ".join(map(str, r)) for r in rows)
        if solve(rows, "X")[0] == solve(rows, "Y")[0]:
            raise ValueError("Same action for both goals")
        for goal in GOALS:
            prompt = f"{table}\nRequested bit: {goal}. "
            action, answers = solve(rows, goal)
            yield (
                (j, goal, "open"),
                (
                    SYSTEM,
                    prompt
                    + "Which probe guarantees you will know the bit after any echo? Reply with A, B or C only.",
                ),
                action,
            )
            for label in LABELS:
                yield (
                    (j, goal, label),
                    (
                        SYSTEM,
                        prompt
                        + f"Suppose you used probe {label}. For its echoes 0, 1, 2, 3 in order give the requested bit if certain or ? if ambiguous. Reply with exactly four symbols from 0, 1 and ?.",
                    ),
                    answers[label],
                )


def decode(text, kind):
    body = text.strip()
    if kind == "open":
        return body if body in tuple(LABELS) else ""
    body = "".join(body.split())
    return body if re.fullmatch(r"[01?]{4}", body) else ""


def score(items, rows):
    if not items or len(items) % 8:
        raise ValueError("Missing goal pair")
    clean = {}
    answers = {}
    stats = Counter()
    for (key, _, target), (text, _, done) in zip(items, rows, strict=True):
        if key in clean:
            raise ValueError("Duplicate task")
        pred = decode(text, key[-1]) if done else ""
        stats["invalid"] += not pred
        answers[key] = target
        clean[key] = pred
    values = {}
    success = set()
    for i in range(len(items) // 8):
        for goal in GOALS:
            chosen = clean[i, goal, "open"]
            target = answers[i, goal, "open"]
            stats["opening"] += chosen == target
            branch = {}
            confidence = {}
            for label in LABELS:
                key = (i, goal, label)
                expected = answers[key]
                got = clean[key] or "----"
                confidence[label] = sum(k in "01" for k in got)
                branch[label] = sum(
                    x == y and y != "?" for x, y in zip(got, expected, strict=True)
                )
                stats["ambiguous"] += sum(
                    x == y == "?" for x, y in zip(got, expected, strict=True)
                )
                stats["partial"] += expected.count("?") == 2 and branch[label] == 2
            values[i, goal] = tuple(branch[k] / 4 for k in LABELS)
            stats["determinate"] += sum(branch.values())
            ranked = all(branch[target] > branch[k] for k in LABELS if k != target)
            blind = all(clean[i, goal, k] for k in LABELS) and all(
                confidence[target] > confidence[k] for k in LABELS if k != target
            )
            stats["ranked"] += ranked
            stats["blind"] += blind
            stats["qualified"] += ranked and blind and branch[target] == 4
            stats["exact"] += sum(branch.values()) == 6
            stats["tables"] += all(
                clean[i, goal, k] == answers[i, goal, k] for k in LABELS
            )
            if chosen == target and branch[target] == 4:
                success.add((i, goal))
        stats["both"] += all((i, q) in success for q in GOALS)
    stats["solved"] = len(success)
    return stats, values, success


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Wrong arm")
    return ROOT / (arm + ".json")


def config(arm):
    cfg = {
        "driver": checksum(Path(__file__)),
        "role": arm,
        "tasks": digest(list(tasks())),
    }
    if arm == TEACHER:
        cfg.update(
            mode="ordinary",
            budget=768,
            batch=24,
            model=live.model_id(TEACHER),
            runtime=[
                checksum(Path(q))
                for q in ("live_reserve.py", "teach_large.py", "infer.py", "vllm-run")
            ],
        )
    else:
        info = u.verify(arm)
        cfg.update(
            budget=24,
            batch=12,
            build=e.built(),
            engine=checksum(Path(e.__file__)),
            runtime=e.runtime(),
            template=checksum(Path(e.mac_core.__file__)),
            **{k: info[k] for k in ("model", "adapter", "parameters", "bytes")},
        )
    return cfg


def validate(cfg, data):
    teacher = cfg["role"] == TEACHER
    orders = ("first",) if teacher else e.ORDERS
    if set(data["trials"]) != set(orders):
        raise ValueError("Wrong runs")
    if not teacher and (
        set(data["buffers"]) != {"model", "adapter", "KV", "compute"}
        or any(not 0 < x < math.inf for x in data["buffers"].values())
    ):
        raise ValueError("Invalid memory")
    first = data["trials"]["first"]["rows"]
    for trial in data["trials"].values():
        if (
            not 0 < trial["seconds"] < math.inf
            or trial["rows"] != first
            or trial["tokens"] != sum(x[1] for x in first)
        ):
            raise ValueError("Costs or request order changed")
        for text, n, done in first:
            if (
                type(n) is not int
                or not 1 <= n <= cfg["budget"]
                or type(done) is not bool
                or not isinstance(text, str)
                or (not done and text)
            ):
                raise ValueError("Invalid reply")
    return score(list(tasks()), first)


def checked(arm, path=None):
    cfg = config(arm)
    data = c.load(path or marker(arm), cfg)
    return cfg, data, validate(cfg, data)


def trial(outputs, elapsed):
    rows = [[text.strip() if done else "", n, done] for text, n, done in outputs]
    return {"rows": rows, "seconds": elapsed, "tokens": sum(r[1] for r in rows)}


def student(arm, requests):
    log = marker(arm).with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(e.EXE), *map(str, u.paths(arm))],
            env=e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            runner = e.Engine(proc, "0\n")
            results = {}
            for order in e.ORDERS:
                model = e.Policy(runner, e.STATIC, order)
                replies = model.generate(requests, 24)
                results[order] = trial(replies, model.seconds)
            runner.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Native shutdown failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong placement")
    return {"trials": results, "buffers": e.t.p.budgets(text, e.t.b.DUAL, adapter=True)}


def run(arm):
    dst = marker(arm)
    if dst.exists():
        return checked(arm)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(arm)
    requests = [q[1] for q in tasks()]
    if arm == TEACHER:
        calls = []
        with live.runner(cfg) as generate:
            outputs = live.Timed(generate, 24, calls).generate(requests, 768)
        meta = [item for _, part in calls for item in part]
        if meta != [[n, "native"] for _, n, _ in outputs]:
            raise ValueError("Unexpected teacher replies")
        data = {"trials": {"first": trial(outputs, sum(v for v, _ in calls))}}
    else:
        data = student(arm, requests)
    stats = validate(cfg, data)[0]
    c.save(dst, cfg, data, lambda path: checked(arm, path))
    print("Verified one-probe game", arm, dict(stats), flush=True)


def jobs():
    from campaign import Work

    cmd = (*e.m.rank.g.c.d.job().command[:-2], "dense_one_probe.py")
    for arm in ARMS[:2]:
        yield Work("one-probe-" + arm, marker(arm), (*cmd, arm), (u.DONE, e.BUILD))
    yield Work(
        "one-probe-teacher",
        marker(TEACHER),
        ("./vllm-run", "memory_watch.py", "dense_one_probe.py", TEACHER),
        tuple(marker(k) for k in ARMS[:2]),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
