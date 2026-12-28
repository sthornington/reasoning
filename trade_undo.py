"""Trace unconditional web requests to individual accepted block exchanges."""

import argparse
import gc
import math

import block_trade as z
import card_order_fit as a
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

w, t, b = z.w, z.t, z.b
N = 24
ARMS = {"14B": ("unwind", "quietundo"), "8B": ("eunwind", "equietundo")}
BASE = w.pg.base(N)


def teacher_for(arm):
    return next(k for k, v in ARMS.items() if arm in v)


def keys(teacher):
    return [f"track-{N}-{arm}" for arm in ARMS[teacher]]


def marker(teacher):
    return z.marker(N, teacher).with_name("undo-" + teacher + ".json")


def examples():
    catalog = read(a.e.SNAPSHOT)
    rows = [a.rows(x, catalog) for x in a.lessons()]
    choices = [
        (group[i]["system"], group[i]["user"]) for i in (0, 2, 4) for group in rows
    ]
    if len(set(choices)) != 72:
        raise ValueError("Changed prompts")
    return choices


def config(teacher):
    source = z.marker(N, teacher)
    doc = read(source)
    base = z.config(N, teacher)
    records = z.verify(N, teacher, doc, base)
    return {
        **base,
        "undo": 1,
        "source": doc["digest"],
        "questions": digest(examples()),
        "edits": keys(teacher),
        "candidate": records[z.keys(N, teacher)[0]]["sha256"],
    }


def changes(before, after):
    result = []
    for i, (x, y) in enumerate(zip(before, after, strict=True)):
        for u, v in zip(sorted(set(y) - set(x)), sorted(set(x) - set(y)), strict=True):
            result.append([i, u, v])
    return result


def move(plan, swap, reverse=False):
    i, u, v = swap
    if reverse:
        u, v = v, u
    return z.exchange(plan, [[None, i, u, v]])


def diffs(left, right):
    return [x - y for x, y in zip(left, right, strict=True)]


def metrics(x):
    if len(x) != 72 or not all(map(math.isfinite, x)):
        raise ValueError("Wrong probe size or output")
    good, no_card, other = [z.average(x[i : i + 24]) for i in (0, 24, 48)]
    return [(good + no_card) / 2, good, no_card, other, other - good]


def attribution(scan):
    start, end = scan["local"], scan["final"]
    metrics(start)
    metrics(end)
    out = []
    for item in scan["moves"]:
        forward = metrics(diffs(item["alone"], start))
        removal = metrics(diffs(end, item["undone"]))
        out.append([(forward[0] + removal[0]) / 2, *forward, *removal])
    return out


def choose(scan):
    values = attribution(scan)
    if not values:
        return [None, None]
    top = max(range(len(values)), key=lambda i: values[i][0])
    quiet = min(
        (j for j in range(len(values)) if j != top),
        key=lambda j: abs(values[j][0]),
        default=None,
    )
    return [top, quiet]


def selected(plan, moves, index):
    return plan if index is None else move(plan, moves[index], True)


def inputs(tok):
    import torch

    seq = a.s.live.pr.tokenize(tok, examples())["direct"]
    for label, ids in (("FACT", a.h.FACT), ("WEB", a.h.WEB)):
        if (
            tuple(tok.encode(p + label, add_special_tokens=False)[0] for p in (" ", ""))
            != ids
        ):
            raise ValueError("Different command token")
    if {
        tok.encode(v, add_special_tokens=False)[0] for v in (" YES", "YES", " NO", "NO")
    } != set(a.s.n.base.s.ANSWER):
        raise ValueError("Different verdict tokens")
    lengths = torch.tensor([len(x) - 1 for x in seq], device="cpu")
    mat = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x) for x in seq], batch_first=True, padding_value=tok.pad_token_id
    )
    return mat, lengths


def probe(engine, questions, plan=None):
    scores = []
    web = list(a.h.WEB)
    other = [*a.h.FACT, *a.s.n.base.s.ANSWER]
    with z.apply(engine, z.mask_tensor(plan, "cuda") if plan is not None else None):
        for ids, ends in zip(*(x.split(12) for x in questions), strict=True):
            logits = a.s.n.base.s.last(engine, (ids, ends))
            scores.extend(
                (logits[:, web].logsumexp(-1) - logits[:, other].logsumexp(-1)).tolist()
            )
    metrics(scores)
    return scores


def scan_masks(engine, questions, initial, final):
    moves = changes(initial, final)
    start = probe(engine, questions, initial)
    end = probe(engine, questions, final)
    rows = []
    for swap in moves:
        alone = probe(engine, questions, move(initial, swap))
        undone = probe(engine, questions, move(final, swap, True))
        rows.append({"swap": swap, "alone": alone, "undone": undone})
        print("Isolated layer", swap[0], len(rows), len(moves), flush=True)
    if (
        probe(engine, questions, initial) != start
        or probe(engine, questions, final) != end
    ):
        raise ValueError("Gate rollback failed")
    return {"local": start, "final": end, "moves": rows}


def verify(teacher, doc, cfg):
    data = doc["data"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or set(data["files"]) != set(keys(teacher))
    ):
        raise ValueError("Different exchange trace")
    old = read(z.marker(N, teacher))["data"]["results"]
    base = old[BASE]["drop"]
    final = old[z.keys(N, teacher)[0]]["drop"]
    moves = changes(base, final)
    trace = data["scan"]
    if [v["swap"] for v in trace["moves"]] != moves:
        raise ValueError("Wrong exchanges")
    for k, j in zip(keys(teacher), choose(trace), strict=True):
        v = data["files"][k]
        plan = selected(final, moves, j)
        if (
            j != v["choice"]
            or v["drop"] != plan
            or t.path(k).stat().st_size != cfg["bytes"]
        ):
            raise ValueError("Wrong restored file")
        if (
            any(
                len(items) != 100 or not all(-1e-5 <= x < math.inf for x in items)
                for items in v["physical"]
            )
            or len(v["physical"]) != 2
        ):
            raise ValueError("Missing teacher check")
        metrics(v["actions"])
        manifest = {
            **t.spec(N),
            "format": k,
            "sha256": v["sha256"],
            "plan": digest([{k: {"drop": x}} for x in plan]),
        }
        if read(t.path(k).with_suffix(".json")) != manifest:
            raise ValueError("Changed file")
    return data


def checked(k):
    teacher = teacher_for(t.role(k)[1])
    cfg = config(teacher)
    return {**cfg, **verify(teacher, read(marker(teacher)), cfg)["files"][k]}


def run(teacher):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(teacher)
    full_key = z.keys(N, teacher)[0]
    records = read(z.marker(N, teacher))["data"]["results"]
    initial, final = (records[k]["drop"] for k in (BASE, full_key))
    parent = b.o.path(b.SOURCE)
    if (
        checksum(parent) != cfg["parent"]
        or checksum(t.path(full_key)) != cfg["candidate"]
        or checksum(t.path(BASE)) != cfg["local"]
    ):
        raise ValueError("Wrong models")
    with torch.no_grad():
        large = w.Student(role=z.TEACHERS[teacher][0], direct=True)
        full = t.calibration(large.tok, "cuda")
        targets = z.targets(large, full)
        del large
        gc.collect()
        torch.cuda.empty_cache()
    with torch.no_grad(), card_focus.deployed(b.SOURCE) as (engine, gg):
        original = t.calibration(engine.tok, "cuda")
        if not torch.equal(full[0], original[0]) or any(
            not torch.equal(x, y) for x, y in zip(full[1], original[1], strict=True)
        ):
            raise ValueError("Different tokenizations")
        batches = [
            [(batch, idx, targets[i][idx]) for batch, idx in z.batches(original, i)]
            for i in (0, 1)
        ]

        def score():
            return [z.measure(engine, tasks) for tasks in batches]

        questions = tuple(v.to("cuda") for v in inputs(engine.tok))
        start = probe(engine, questions)
        scan = scan_masks(engine, questions, initial, final)
        if probe(engine, questions) != start:
            raise ValueError("Probe changed model")
        data = {"scan": scan, "files": {}, "ends": {}}
        for k in (BASE, full_key):
            with w.decoded(engine, gg, t.path(k), records[k]["drop"], True):
                if score() != records[k]["physical"]:
                    raise ValueError("KL replay changed")
                data["ends"][k] = probe(engine, questions)
        for k, i in zip(keys(teacher), choose(scan), strict=True):
            plan = selected(final, changes(initial, final), i)
            with t.rollback(engine) as weights:
                for layer, values, gone in zip(
                    t.core.layers_of(engine), weights, plan, strict=True
                ):
                    t.core.assign(layer, t.gather(values, gone, b.BLOCK))
                response = probe(engine, questions)
                sha = t.save_reload(engine, gg, k, plan)
                if probe(engine, questions) != response:
                    raise ValueError("Changed output on reload")
                data["files"][k] = {
                    "choice": i,
                    "sha256": sha,
                    "drop": plan,
                    "actions": response,
                    "physical": score(),
                }
                print(
                    k,
                    i,
                    metrics(response),
                    z.average(data["files"][k]["physical"][1]),
                    flush=True,
                )
            if probe(engine, questions) != start:
                raise ValueError("Rollback failed")
    if (
        checksum(parent) != cfg["parent"]
        or checksum(t.path(full_key)) != cfg["candidate"]
    ):
        raise ValueError("Modified source")
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(teacher, doc, config(teacher))
    write(marker(teacher), doc)
    checked(keys(teacher)[0])


def job(teacher):
    from campaign import Work

    return Work(
        "undo-" + teacher,
        marker(teacher),
        ("./torch-run", "trade_undo.py", teacher),
        (z.marker(N, teacher),),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("teacher", choices=ARMS)
    run(cli.parse_args().teacher)
