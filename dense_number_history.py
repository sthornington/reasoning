"""Supply the minimal correct calls and score the final action on every catalog task."""

import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import dense_number_actions as a
from binding_portable import checksum
from skills_probe import digest
from width_study import read

e, p, n, u = a.e, a.pack, a.n, a.u
ROOT = p.ROOT / "correct-history"
ORDER = (u.D, u.UNION, n.WORST, n.SIGN, n.LOW)
task = e.g.e


def marker(arm):
    if arm not in ORDER:
        raise ValueError("Unknown file")
    return ROOT / (arm + ".json")


def inputs():
    cat = read(e.g.h.x.h.SNAPSHOT)
    e.g.h.x.h.validate(cat)
    items = []
    for tag, bench in (("Search A", e.g.t.task), ("Search B", e.g)):
        for q in bench.panel():
            history = [(k, task.keys(q)[k]) for k in task.NEEDS[q["need"]]]
            request = bench.render(q, history, cat, bench.book)
            items.append((tag, q, history, request, bench.book))
    if len(items) != 240 or sum(not t[2] for t in items) != 48:
        raise ValueError("Wrong panel")
    return items, cat


def layout(arm):
    if arm in n.METHODS:
        cfg, paths = a.layout(arm)
        src = a.marker(arm)
    else:
        cfg = e.config(arm)
        paths = u.paths(arm)
        src = e.marker(arm)
    original = e.c.load(src, cfg)
    hits, doc = e.validate(cfg, original)[e.STATIC]
    rows = [entry for group in e.v.replay(doc, "direct") for entry in group]
    items, cat = inputs()
    return (
        {
            "reference": cfg,
            "paths": digest(rows),
            "driver": checksum(Path(__file__)),
            "contexts": digest([x[3] for x in items]),
        },
        paths,
        (items, cat, rows, hits),
    )


def reached(history, actions):
    return (
        len(actions) > len(history)
        and [tuple(t[:2]) for t in actions[: len(history)]] == history
    )


def validate(data, study):
    items, cat, baseline, hits = study
    if set(data) != set(e.ORDERS):
        raise ValueError("Missing order")
    trials = [data[k] for k in e.ORDERS]
    for run in trials:
        if (
            not math.isfinite(run["seconds"])
            or run["seconds"] <= 0
            or len(run["outputs"]) != len(items)
            or run["tokens"] != sum(r[1] for r in run["outputs"])
        ):
            raise ValueError("Bad run")
    if trials[0]["outputs"] != trials[1]["outputs"]:
        raise ValueError("Changed order")
    stats = Counter()
    solved = set()
    support = set()
    answers = {}
    for item, original, result in zip(
        items, baseline, trials[0]["outputs"], strict=True
    ):
        tag, q, history, _, book = item
        text, length, done = result
        if (
            q["uid"] != original["uid"]
            or not isinstance(text, str)
            or type(done) is not bool
            or type(length) is not int
            or not 1 <= length <= 24
            or (not done and (length != 24 or text))
        ):
            raise ValueError("Invalid response")
        kind, key = task.parse(text, done, book)
        path = original["actions"]
        same = reached(history, path)
        if same and [kind, key, length] != path[len(history)]:
            raise ValueError("Matched prompt produced a different next action")
        if not history:
            if not same:
                raise ValueError("Lost reading control")
            stats["reading"] += 1
            continue
        qid = (tag, (q["name"], q["condition"], q["above"]))
        stats["reached"] += same
        solved_here = False
        if kind == "answer":
            verdict, card, value = key.split()
            cited = card == q["card"] and float(value) == cat[q["month"]]["magnitude"]
            correct = verdict == task.target(q, cat)
            solved_here = cited and correct
            if cited:
                support.add(qid)
                answers[qid] = verdict
            stats["solved" if solved_here else "wrong" if cited else "citation"] += 1
        else:
            stats["other"] += 1
        if solved_here:
            solved.add(qid)
        if (qid in hits["search"]) != (same and solved_here):
            raise ValueError("Autonomous success is not explained by path and answer")
    if (
        stats["reading"] != 48
        or sum(stats[k] for k in ("solved", "wrong", "citation", "other")) != 192
        or len(solved) != stats["solved"]
        or len(support) != stats["solved"] + stats["wrong"]
    ):
        raise ValueError("Missing history")
    return stats, solved, support, answers, hits["search"]


def checked(arm, path=None):
    cfg, _, study = layout(arm)
    return validate(e.c.load(path or marker(arm), cfg), study)


def run(arm):
    dst = marker(arm)
    if dst.exists():
        return checked(arm)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, files, study = layout(arm)
    requests = [x[3] for x in study[0]]
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(e.EXE), *map(str, files)],
            env=e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            runner = e.Engine(proc, "0\n")
            data = {}
            for order in e.ORDERS:
                policy = e.Policy(runner, e.STATIC, order)
                start = time.perf_counter()
                outputs = [list(x) for x in policy.generate(requests, 24)]
                data[order] = {
                    "seconds": time.perf_counter() - start,
                    "outputs": outputs,
                    "tokens": policy.tokens,
                }
            runner.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Failed shutdown")
        finally:
            if proc.poll() is None:
                proc.terminate()
    if "offloaded 27/27 layers to GPU" not in log.read_text(errors="replace"):
        raise ValueError("Wrong device")
    result = validate(data, study)
    e.c.save(dst, cfg, data, lambda path: checked(arm, path))
    print("Verified", arm, result[0], flush=True)


def jobs():
    from campaign import Work

    cmd = (*n.m.rank.g.c.d.job().command[:-2], "dense_number_history.py")
    for arm in ORDER:
        src = a.marker(arm) if arm in n.METHODS else e.marker(arm)
        yield Work("history-calls-" + arm, marker(arm), (*cmd, arm), (src,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
