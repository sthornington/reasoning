"""Expand the qualified 2,048-token information game teacher to 16 fitting boards."""

import math
import time
from pathlib import Path

import dense_probe_limit as limit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p = limit.p
c = p.c
COUNT = 16
CAP = 2048
BATCH = 24
ROOT = p.ROOT / "expanded"
DONE = ROOT / "teacher.json"
DIRECT, VERIFIED, BLIND, EXACT, OPPOSITE = RULES = (
    "choice",
    "verified",
    "predicted",
    "exact",
    "opposite",
)


def pilot():
    runs, scores = limit.checked()
    _, old, _ = p.checked(p.TEACHER)
    _, prior = limit.breakdown(p.tasks(), old["trials"]["first"]["rows"], 768)
    rec = runs[str(CAP)]
    _, solved = limit.breakdown(p.tasks(), rec["rows"], CAP)
    if not prior <= solved or len(prior) != 13 or scores[CAP][0]["qualified"] < 6:
        raise ValueError("The original teaching criterion failed")
    return rec


def config():
    qs = list(p.tasks(COUNT))
    if (
        len(qs) != 128
        or qs[:32] != list(p.tasks())
        or len({pair for _, pair, _ in qs}) != 128
    ):
        raise ValueError("Changed pilot")
    return {
        "source": checksum(Path(__file__)),
        "prior": read(limit.DONE)["digest"],
        "engine": limit.cfg(),
        "tasks": digest(qs),
        "batch": BATCH,
        "budget": CAP,
    }


def probability(values):
    w = [math.exp(4 * x) for x in values]
    return [v / sum(w) for v in w]


def targets(tasks, rows):
    stats, verified, _ = p.score(tasks, rows)
    clean = {
        key: p.decode(text, key[-1]) if done else ""
        for (key, _, _), (text, _, done) in zip(tasks, rows, strict=True)
    }
    truth = {key: value for key, _, value in tasks}
    result = {rule: [] for rule in RULES}
    for i in range(len(tasks) // 8):
        for goal, other in (("X", "Y"), ("Y", "X")):
            vote = clean[i, goal, "open"]
            result[DIRECT].append(
                probability([float(probe == vote) for probe in p.LABELS])
            )
            result[VERIFIED].append(probability(verified[i, goal]))
            result[OPPOSITE].append(probability(verified[i, other]))
            for rule, source in ((BLIND, clean), (EXACT, truth)):
                result[rule].append(
                    probability(
                        [
                            sum(ch in "01" for ch in source[i, goal, probe]) / 4
                            for probe in p.LABELS
                        ]
                    )
                )
    return stats, result


def duplicate_map(values):
    return {arm: next(k for k in RULES if values[k] == values[arm]) for arm in RULES}


def validate(block, max_count):
    rows = block["rows"]
    if (
        len(rows) > max_count
        or len(rows) % BATCH
        or not 0 <= block["seconds"] < math.inf
    ):
        raise ValueError("Incomplete batch")
    for text, n, done in rows:
        if (
            type(n) is not int
            or type(done) is not bool
            or not isinstance(text, str)
            or not 0 < n <= CAP
            or (not done and (text or n != CAP))
        ):
            raise ValueError("Invalid response")


def checked(file=None):
    data = c.load(file or DONE, config())
    first = pilot()
    if data["rows"][:32] != first["rows"] or len(data["rows"]) != 128:
        raise ValueError("Different pilot records")
    validate(
        {"rows": data["rows"][32:], "seconds": data["seconds"] - first["seconds"]}, 96
    )
    stats, probs = targets(list(p.tasks(COUNT)), data["rows"])
    if (
        data["tokens"] != sum(row[1] for row in data["rows"])
        or data["values"] != probs
        or data["owners"] != duplicate_map(probs)
    ):
        raise ValueError("Target mismatch")
    return data, stats


def trainable():
    data, stats = checked()
    if stats["qualified"] < 24:
        raise ValueError("Insufficient verified teacher outcomes")
    return data


def run():
    if DONE.exists():
        return checked()
    from teach_large import LargeTeacher

    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    first = pilot()
    items = list(p.tasks(COUNT))
    part = DONE.with_suffix(".progress")
    saved = c.load(part, cfg) if part.is_file() else {"rows": [], "seconds": 0.0}
    validate(saved, 96)
    if len(saved["rows"]) < 96:
        engine = LargeTeacher(context=3072, memory_fraction=0.695)
        engine.thinking = True
        for start in range(32 + len(saved["rows"]), 128, BATCH):
            queries = [v[1] for v in items[start : start + BATCH]]
            begin = time.perf_counter()
            out = engine.generate(queries, CAP)
            saved["seconds"] += time.perf_counter() - begin
            if len(out) != BATCH:
                raise ValueError("Missing replies")
            saved["rows"].extend(
                [text.strip() if done else "", n, done] for text, n, done in out
            )
            validate(saved, 96)
            c.save(part, cfg, saved, lambda path: c.load(path, cfg))
            print("Verified responses", start + BATCH, flush=True)
    rows = first["rows"] + saved["rows"]
    stats, probs = targets(items, rows)
    data = {
        "rows": rows,
        "values": probs,
        "owners": duplicate_map(probs),
        "seconds": first["seconds"] + saved["seconds"],
        "tokens": sum(v[1] for v in rows),
    }
    c.save(DONE, cfg, data, checked)
    part.unlink(missing_ok=True)
    print("Qualified", stats["qualified"], "of 32", data["owners"], flush=True)


def job():
    from campaign import Work

    return Work(
        "probe-expanded-120b",
        DONE,
        ("./vllm-run", "memory_watch.py", "dense_probe_expand.py"),
        (limit.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
