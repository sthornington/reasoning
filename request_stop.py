"""Select one physical exchange for the transition from lookup to verdict."""

import argparse
import random

import argument_fit as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

a, z, t = f.a, f.z, f.t
ARMS = {"14B": ("finish", "finishcontrol"), "8B": ("efinish", "efinishcontrol")}
SEED = 730453
N = 8
TOKENS = "07eea6b2acb8385dba13a13c7a1547421a802d0c9ecd3cc1e84860570bd1af1c"


def source(teacher):
    return f.keys(24, teacher)[0]


def keys(teacher):
    return [f"track-24-{tag}" for tag in ARMS[teacher]]


def teacher_for(tag):
    return next(g for g in ARMS if tag in ARMS[g])


def marker(teacher):
    if teacher not in ARMS:
        raise ValueError("Unknown starting file")
    return t.ROOT / ("finish-" + teacher + ".json")


def histories():
    cat = read(a.lesson.e.SNAPSHOT)
    result = []
    for panel in a.panels():
        fold = []
        for i in range(0, len(panel), 4):
            answer = panel[i][1]["gold"]
            for kind, example, _ in panel[i + 2 : i + 4]:
                cmd = example["gold"]
                month = cmd.split()[1]
                if not cmd.startswith("WEB ") or kind not in ("clean", "wrong"):
                    raise ValueError("Wrong initial action")
                head, last = example["user"].rsplit("\n", 1)
                if last != "Lookups remaining: 2. Next action?":
                    raise ValueError("Unexpected prompt")
                # Produce the actual tool history via the same runtime renderer.
                q = {
                    "q": head,
                    "month": month,
                    "name": panel[i + 1][1]["gold"].split()[1],
                    "need": "both",
                }
                system, user = a.lesson.e.prompt(q, [("web", month)], cat)
                if system != example["system"] or not user.startswith(
                    head + "\nAction " + cmd + "\n"
                ):
                    raise ValueError("Invalid history")
                fold.append({"system": system, "user": user, "gold": answer})
        result.append(fold)
    if len({r["user"] for fold in result for r in fold}) != 48:
        raise ValueError("Distinct histories required")
    return result


def encode(tok):
    import transfer

    rows = []
    for initial, final in zip(a.encode(tok), histories(), strict=True):
        panel = []
        for i in range(0, 24, 2):
            panel.extend((*transfer.encode(tok, x), None) for x in final[i : i + 2])
            panel.extend(initial[2 * i + 2 : 2 * i + 4])
        rows.append(panel)
    if digest(rows) != TOKENS:
        raise ValueError("Changed paired tokens " + digest(rows))
    return rows


def config(teacher):
    base = f.checked(source(teacher))
    return {
        **t.spec(24),
        "before": base["sha256"],
        "initial": digest(base["drop"]),
        "complete": 1,
        "arms": keys(teacher),
        "requests": digest(histories()),
        "inputs": TOKENS,
        "draw": SEED,
        "offers": N,
        "batch": z.BATCH,
    }


def probe(engine, batches, mask=None):
    import torch

    train = mask is not None and mask.requires_grad
    rows = []
    with torch.set_grad_enabled(train), z.apply(engine, mask):
        for inputs, labels, layout in batches:
            cost, values = a.costs(z.w.logits(engine, inputs), labels, layout)
            if train:
                cost.backward()
            rows.extend(values)
            del cost
    loss(rows)
    return rows


def loss(rows):
    return sum(a.parts({"reason": [0.0] * 64, "actions": rows})[1:]) / 3


def protected(rows):
    return {
        (i, j) for i, row in enumerate(rows) for j in (3, 5) if j < len(row) and row[j]
    }


def select(start, options):
    keep = protected(start)
    values = [loss(start), *(loss(item) for item in options)]
    return min(
        [0] + [i for i, item in enumerate(options, 1) if keep <= protected(item)],
        key=values.__getitem__,
    )


def verify(teacher, doc, cfg):
    data = doc["data"]
    base = source(teacher)
    record = data["results"]
    before = f.checked(base)
    initial = before["drop"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or set(record) != {base, *keys(teacher)}
        or record[base]["physical"][0] != data["start"]
        or record[base]["drop"] != initial
        or record[base]["sha256"] != cfg["before"]
    ):
        raise ValueError("Unmatched student")
    moves = z.propose(initial, data["derivative"], 0, N)
    orders = [moves, z.control(initial, moves, random.Random(SEED))]
    for i, k in enumerate(keys(teacher)):
        trial = data["trials"][k]
        if trial["moves"] != orders[i] or len(trial["rows"]) != N:
            raise ValueError("Different search")
        plans = [initial] + [z.exchange(initial, [m]) for m in orders[i]]
        choice = select(data["start"], trial["rows"])
        r = record[k]
        manifest = {
            **t.spec(24),
            "format": k,
            "sha256": r["sha256"],
            "plan": digest([{k: {"drop": x}} for x in r["drop"]]),
        }
        if (
            r["drop"] != plans[choice]
            or trial["choice"] != choice
            or read(t.path(k).with_suffix(".json")) != manifest
            or t.path(k).stat().st_size != cfg["bytes"]
            or (choice == 0) != (r["sha256"] == cfg["before"])
        ):
            raise ValueError("Changed selection")
        if r["physical"][0] != ([data["start"]] + trial["rows"])[choice]:
            raise ValueError("Masked and reloaded training decisions differ")
    for r in record.values():
        if len(r["physical"]) != 2:
            raise ValueError("Missing checks")
        for panel in r["physical"]:
            loss(panel)
    return record


def checked(k):
    teacher = teacher_for(t.role(k)[1])
    cfg = config(teacher)
    return {**cfg, **verify(teacher, read(marker(teacher)), cfg)[k]}


def run(teacher):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(teacher)
    base = source(teacher)
    initial = f.checked(base)["drop"]
    if checksum(t.path(base)) != cfg["before"]:
        raise ValueError("Different input")
    with card_focus.deployed(t.b.SOURCE) as (engine, gg):
        batches = [
            list(a.batches(panel, engine.tok.pad_token_id, z.BATCH, "cuda"))
            for panel in encode(engine.tok)
        ]
        original = probe(engine, batches[0])
        gate = z.mask_tensor(initial, "cuda", True)
        start = probe(engine, batches[0], gate)
        if (
            gate.grad is None
            or not torch.isfinite(gate.grad).all()
            or not gate.grad.abs().sum()
        ):
            raise ValueError("Invalid derivative")
        derivative = gate.grad.tolist()
        moves = z.propose(initial, derivative, 0, N)
        data = {"derivative": derivative, "start": start, "trials": {}, "results": {}}
        with torch.no_grad():
            with z.w.decoded(engine, gg, t.path(base), initial, True):
                scores = [probe(engine, b) for b in batches]
                if scores[0] != start:
                    raise ValueError("Different initial commands")
                data["results"][base] = {
                    "drop": initial,
                    "sha256": cfg["before"],
                    "physical": scores,
                }
            for k, candidates in zip(
                keys(teacher),
                (moves, z.control(initial, moves, random.Random(SEED))),
                strict=True,
            ):
                tests = []
                for proposal in candidates:
                    plan = z.exchange(initial, [proposal])
                    tests.append(probe(engine, batches[0], z.mask_tensor(plan, "cuda")))
                j = select(start, tests)
                plan = z.exchange(initial, [candidates[j - 1]]) if j else initial
                data["trials"][k] = {"moves": candidates, "rows": tests, "choice": j}
                with t.rollback(engine) as orig:
                    for layer, w, drop in zip(
                        t.core.layers_of(engine), orig, plan, strict=True
                    ):
                        t.core.assign(layer, t.gather(w, drop, t.b.BLOCK))
                    scores = [probe(engine, b) for b in batches]
                    sha = t.save_reload(engine, gg, k, plan)
                    if [probe(engine, b) for b in batches] != scores:
                        raise ValueError("Changed exported commands")
                if probe(engine, batches[0]) != original:
                    raise ValueError("Rollback failed")
                data["results"][k] = {"drop": plan, "sha256": sha, "physical": scores}
                print(k, "choice", j, "check", loss(scores[1]), flush=True)
    if checksum(t.path(base)) != cfg["before"]:
        raise ValueError("Source changed")
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(teacher, doc, config(teacher))
    write(marker(teacher), doc)
    checked(keys(teacher)[0])


def job(teacher):
    import gate_trial as g
    from campaign import Work

    return Work(
        "request-stop-" + teacher,
        marker(teacher),
        ("./torch-run", "request_stop.py", teacher),
        (t.receipt(source(teacher)), g.marker(source(teacher), "direct")),
    )


def sequences(rows, prior):
    loss(rows)
    loss(prior)

    def hits(panel, j):
        return {i for i, v in enumerate(panel[j::4]) if v[3]}

    out = []
    for j in (0, 1):
        after = hits(rows, j)
        before = hits(rows, j + 2)
        base = hits(prior, j) & hits(prior, j + 2)
        out.extend(
            [len(before), len(after), len(before & after), len(base - (before & after))]
        )
    return out


def stages(rows, prior, distracted):
    """Which of the two supplied-history predictions changed on each new win?"""

    def sets(panel):
        loss(panel)
        start = int(distracted)
        return [
            {i for i, v in enumerate(panel[j::4]) if v[3]} for j in (start + 2, start)
        ]

    before, after = sets(rows)
    old_before, old_after = sets(prior)
    gains = (before & after) - (old_before & old_after)
    return [
        len(gains & old_after),
        len(gains & old_before),
        len(gains - old_after - old_before),
        len(after - old_after),
        len(old_after - after),
    ]


def transitions(cases, rows, score):
    labels = {}
    for q, result in zip(cases, rows, strict=True):
        if q["uid"] != result["uid"]:
            raise ValueError("Reordered stopping trials")
        if q["condition"] != "mismatch":
            continue
        item = q["name"], q["condition"], q["above"]
        if item in labels:
            raise ValueError("Duplicate stopping trial")
        if item not in score["first"]:
            label = "opening"
        elif item in score["minimal"]:
            label = "done"
        else:
            action, arg, _ = result["actions"][1]
            if action == "web" and arg == q["month"]:
                label = "repeat"
            else:
                label = "wrong" if action == "answer" else "other"
        labels[item] = label
    return labels


def repeated_changes(start, end):
    if start.keys() != end.keys():
        raise ValueError("Different stopping trials")
    old = {k for k, action in start.items() if action == "repeat"}
    new = {k for k, action in end.items() if action == "repeat"}
    return [
        len(old),
        *(
            sum(end[k] == v for k in old)
            for v in ("repeat", "done", "wrong", "opening", "other")
        ),
        len(new - old),
        sum(start[k] == "done" for k in new - old),
    ]


def repetitions(arms):
    import gate_trial as g
    from followups import row

    def labels(k, mode):
        stats, _ = g.checked(k, mode)
        return transitions(g.panel(), read(g.marker(k, mode))["data"]["rows"], stats)

    table = []
    for mode, limit in g.t.MODE.items():
        if not g.marker(arms[0], mode).exists():
            continue
        start = labels(arms[0], mode)
        for k in arms[1:]:
            if g.marker(k, mode).exists():
                table.append(
                    row(limit, t.FILES[k], *repeated_changes(start, labels(k, mode)))
                )
    return table


def report():
    import argument_progress as ap
    from followups import row

    choices, table, behavior, cost, finish = [], [], [], [], []
    matched = []
    stages_changed = []
    for guide in ARMS:
        if not marker(guide).is_file():
            continue
        cfg = config(guide)
        doc = read(marker(guide))
        results = verify(guide, doc, cfg)
        base = source(guide)
        arms = [base, *keys(guide)]
        initial = doc["data"]["start"]
        keep = protected(initial)
        for k in arms:
            tr, check = results[k]["physical"]
            table.append(
                row(
                    t.FILES[k],
                    f"{loss(tr):.4f}",
                    f"{loss(check):.4f}",
                    *sequences(check, results[base]["physical"][1]),
                )
            )
            if k != base:
                for distracted in (False, True):
                    stages_changed.append(
                        row(
                            t.FILES[k],
                            "Distracted" if distracted else "Clean",
                            *stages(check, results[base]["physical"][1], distracted),
                        )
                    )
                item = doc["data"]["trials"][k]
                j = item["choice"]
                layer = item["moves"][j - 1][1] if j else "Unchanged"
                allowed = [keep <= protected(r) for r in item["rows"]]
                better = [loss(r) < loss(initial) for r in item["rows"]]
                choices.append(
                    row(
                        t.FILES[k],
                        sum(better),
                        sum(allowed),
                        sum(x and y for x, y in zip(allowed, better, strict=True)),
                        layer,
                        f"{cfg['parameters']:,}",
                        f"{cfg['bytes']:,}",
                    )
                )
        b, c = ap.deployed.comparisons(base, arms)
        behavior += b
        cost += c
        finish += ap.completion(arms)
        matched += repetitions(arms)
    if not table:
        return []
    lines = [
        "### Can one block teach a student to stop after the right lookup?",
        "",
        "Each [intervention](ACTIVATIONS.md#can-one-block-teach-a-student-to-stop-after-the-right-lookup) starts at a full-command file and tests eight single exchanges separately. Better reduces loss. Preserved retains every previously correct training sequence and month digit. The best candidate meeting both criteria is exported, with the unedited file as fallback.",
        "",
        "| File | Better /8 | Preserved /8 | Both /8 | Selected layer | Parameters | Bytes |",
        "|---|---:|---:|---:|---|---:|---:|",
        *choices,
        "",
        "Count all tokens correct, including termination, on twelve questions from six check exhibits. Before is a web command. After is the verdict in a supplied history that contains the correct request and observation. Both requires success on each. Lost counts paired successes of the starting file lost after the edit. Each token receives its correct preceding context.",
        "",
        "| File | Train | Check | Clean before | After | Both | Lost | Distracted before | After | Both | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "For each newly complete sequence, which previously incorrect step became correct? The last two columns count changes in final answers across all twelve questions with the correct lookup supplied.",
        "",
        "| File | Condition | Request alone | Answer alone | Both steps | Answers gained | Answers lost |",
        "|---|---|---:|---:|---:|---:|---:|",
        *stages_changed,
        "",
    ]
    if behavior:
        lines += [
            "Autonomous results relative to the full-command starting file. Gained and lost count changes on the same 120B successes. All lost includes every lost starting success.",
            "",
            "| Panel | Model | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *behavior,
            "",
            "For correct first requests, the next action breaks down as in the [verdict check](reports/cognition.md#what-happens-after-a-correct-first-web-request).",
            "",
            "| Tokens | Model | State | At least first | Done | Less than first | Done | Again | Verdict | Source | Other | Both /12 |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *finish,
            "",
            "On distracted trials, trace the exact questions where the starting file repeated a correct web request immediately. The next five columns partition those trials. New repeats count different questions that acquired this error, including any previously solved.",
            "",
            "| Tokens | File | Original repeats | Still repeats | Solved | Wrong answer | Lost opening | Other | New repeats | Of which solved before |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *matched,
            "",
            "Runtime buffers and total batched inference time on the local GB10.",
            "",
            "| Panel | File | MiB | Seconds |",
            "|---|---|---:|---:|",
            *cost,
            "",
        ]
    return lines


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("teacher", choices=ARMS)
    run(cli.parse_args().teacher)
