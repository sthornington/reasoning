"""Reread self-generated work with a bounded, answer-blind suffix rule."""

import sys
from pathlib import Path
from time import monotonic

import dense_scale_verdict_native as n
from binding_portable import checksum
from skills_probe import digest
from width_study import read

w, d, j = n.w, n.d, n.j
c = w.c
SCRIPT = Path(__file__)
ROOT = n.v.ROOT / "live"
KEEP, DROP, NEIGHBOR = "keep", "drop", "neighbor"
METHODS = (KEEP, DROP, NEIGHBOR)
ORDER = (*w.FILES, c.RESET)
SYMBOLS = frozenset(x for pair in n.PAIRS for x in pair)
CAP, END, LIMIT = w.reserve.CAP, w.reserve.END, w.reserve.LIMIT


def select(path):
    for i in range(len(path) - 1, max(-1, len(path) - 3), -1):
        if path[i] in SYMBOLS:
            return i
    return None


def transform(path, method):
    if method not in METHODS:
        raise ValueError("Unexpected rule")
    index = select(path)
    if index is None or method == KEEP:
        return path.copy()
    if method == NEIGHBOR:
        if not index:
            return path.copy()
        index -= 1
    return path[:index] + path[index + 1 :]


def work(reply):
    ids = reply["tokens"]
    if (
        reply["stop_type"] not in ("limit", "eos")
        or reply["truncated"]
        or len(ids) != reply["tokens_predicted"]
        or not 0 < len(ids) <= CAP
        or (reply["stop_type"] == "eos") != (ids[-1] == 2)
        or 2 in ids[:-1]
    ):
        raise ValueError("Invalid work stream")
    end, prefix = w.reserve.split(ids, CAP)
    if end == "closed":
        prefix = ids[: ids.index(35)]
    return prefix, len(ids), end


def prepare(engine, ids):
    if not ids or any(x[-4:] != [34, *END] for x in ids):
        raise ValueError("Need open work")
    first = engine.complete([x[:-3] for x in ids], CAP, cache_prompt=False)
    if len(first) != len(ids):
        raise ValueError("Missing work")
    return [work(x) for x in first]


def finish(direct, ids, history, method):
    paths = [transform(p, method) for p, _, _ in history]
    answers = direct.complete(w.fixed(ids, paths), LIMIT, cache_prompt=False)
    result = []
    for (_, used, end), reply in zip(history, answers, strict=True):
        text, k, done = direct.decode(reply, LIMIT)
        cost = used + len(END) + k + int(done)
        if not 1 <= cost <= w.reserve.BUDGET:
            raise ValueError("Over budget")
        result.append([text, cost, done, end])
    return result


def generate(client):
    engine = w.e.pr.Portable(client, w.SLOTS, "deliberating")
    direct = w.e.pr.Portable(client, w.SLOTS, "direct")
    qs, ids = runner.joined()
    rows = {m: [] for m in METHODS}
    elapsed = {m: 0.0 for m in METHODS}
    histories = []
    pre = 0.0
    for i in range(0, len(ids), w.SLOTS):
        group = ids[i : i + w.SLOTS]
        start = monotonic()
        hist = prepare(engine, group)
        pre += monotonic() - start
        histories.extend(list(record) for record in hist)
        for method in METHODS:
            start = monotonic()
            batch = finish(direct, group, hist, method)
            elapsed[method] += monotonic() - start
            rows[method].extend(
                [[q.uid, *a] for q, a in zip(qs[i : i + w.SLOTS], batch, strict=True)]
            )
        if len(histories) % 96 == 0:
            print("Reconsidered", len(histories), flush=True)
    return {"rows": rows, "prefixes": histories, "pre": pre, "post": elapsed}


runner = j.d.previous.isolate(w)
runner.ROOT = ROOT
runner.SCRIPT = SCRIPT
runner.STEPS = tuple((w.WRITE, m) for m in ORDER)
setup = runner.config


def config(task, m):
    return {
        **setup(task, m),
        "author": checksum(w.SCRIPT),
        "symbols": sorted(SYMBOLS),
        "trigger": read(n.v.suffix.marker(c.RESET))["digest"],
    }


def check_data(qs, ids, doc):
    if (
        doc["inputs"] != digest(ids)
        or set(doc["rows"]) != set(METHODS)
        or set(doc["post"]) != set(METHODS)
        or not 0 < doc["pre"] < doc["seconds"] < 7200
        or not 0 < sum(doc["buffers"].values()) < 1e6
    ):
        raise ValueError("Invalid cost or identity")
    if (
        not all(0 < t < doc["seconds"] for t in doc["post"].values())
        or doc["pre"] + sum(doc["post"].values()) > doc["seconds"]
    ):
        raise ValueError("Bad arm cost")
    for rows in doc["rows"].values():
        w.v.validate(qs, rows, w.reserve.BUDGET)
        for (path, used, end), a in zip(doc["prefixes"], rows, strict=True):
            if (
                end != a[4]
                or not len(path) <= used <= CAP
                or not 1 <= a[2] - used - len(END) <= LIMIT
                or any(
                    type(x) != int or not 0 <= x < 131072 or x in (2, 35) for x in path
                )
            ):
                raise ValueError("Changed work or accounting")
            if (
                (end == "early" and len(path) + 1 != used)
                or (end == "limit" and len(path) != CAP)
                or (end == "closed" and len(path) >= used)
            ):
                raise ValueError("Invalid termination")
    return doc


def checked(task, m, file=None):
    doc = j.c.load(file or runner.marker(task, m), config(task, m))
    check_data(*runner.joined(), doc)
    if m == c.RESET:
        baseline = checked(task, w.ZERO)
        if any(doc[key] != baseline[key] for key in ("rows", "prefixes")):
            raise ValueError("Changed decisions after reloading")
    return doc


runner.config, runner.write_work, runner.checked = config, generate, checked


def jobs():
    from campaign import Work

    deps = [n.v.suffix.marker(c.RESET)]
    for m in ORDER:
        path = runner.marker(w.WRITE, m)
        yield Work(
            "verdict-live-" + m,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        runner.run(w.WRITE, sys.argv[1])
