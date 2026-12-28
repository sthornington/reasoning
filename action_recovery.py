"""Fit verified teacher commands at the student's own action boundaries."""

import argparse
import json
import math
import subprocess
import sys
from collections import Counter
from statistics import mean

import reasoned_action as r
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

a, f, g = r.a, r.f, r.g
p, s, d = f.p, a.s, a.d
EXAMPLES = 192


def marker(kind):
    return r.marker(kind).with_name("recovery.json")


def arms(kind):
    return [k for k in f.RECOVERY if f.family(k) == kind]


def lessons():
    batches = f.training()
    rows = [x for step in batches for x in step]
    if (
        len(batches) != p.STEPS
        or any(len(batch) != 8 for batch in batches)
        or len(rows) != EXAMPLES
        or len({v["user"] for v in rows}) != EXAMPLES
    ):
        raise ValueError("Unmatched teacher command schedule")
    return rows


def rule_matches(rows, questions, catalog, source_text):
    """Audit whether the task rules already determine the teacher labels."""
    by_text = {q["q"]: q for q in questions if q["need"] == "both"}
    correct = 0
    for item in rows:
        lines = item["user"].splitlines()
        q = by_text[lines[0]]
        if source_text(catalog, "facts", q["name"]) not in lines[1:]:
            expected = "FACT " + q["name"]
        elif source_text(catalog, "web", q["month"]) not in lines[1:]:
            expected = "WEB " + q["month"]
        else:
            value = catalog[q["month"]]["magnitude"]
            yes = (value >= q.get("threshold", 7.0)) == q["above"]
            expected = f"{'YES' if yes else 'NO'} {q['card']} {value}"
        correct += expected == item["gold"]
    return correct


def config(kind):
    source = r.config(kind)
    selected = r.checked(kind)["selected"]
    if selected["best"] == selected["random"] or set(selected["best"]) & set(
        selected["random"]
    ):
        raise ValueError("Overlapping choice")
    return {
        **source,
        "version_recovery": 1,
        "layers": selected,
        "training": digest(lessons()),
        "guard": digest(p.guards()),
        "lr": p.LR,
        "steps": p.STEPS,
        "seed": f.SEED,
    }


def generate(kind):
    cfg = config(kind)
    prompts = [(q["system"], q["user"]) for q in lessons()]
    with r.generator(cfg) as engine:
        opening = r.encode_prompts(engine.client, prompts)
        work = r.generate_work(engine, opening)
        print("Work counts", r.stats(work["output"], EXAMPLES), flush=True)
    msg = {"config": cfg, "work": work, "digest": digest(work)}
    subprocess.run(
        ["./torch-run", "action_recovery.py", "fit", kind],
        input=json.dumps(msg).encode(),
        check=True,
    )
    checked(kind)


def targets(tok, record):
    rows = lessons()
    ids = g.e.pr.tokenize(tok, [(q["system"], q["user"]) for q in rows])["deliberating"]
    if digest(ids) != record["inputs"] or any(x[-1] != 34 for x in ids):
        raise ValueError("Unmatched tokenization")
    r.check_work(record["output"], EXAMPLES)
    examples = []
    for prefix, q, (work, _, _) in zip(ids, rows, record["output"], strict=True):
        command = tok.encode(q["gold"], add_special_tokens=False)
        if (
            tok.decode(command) != q["gold"]
            or not 1 < len(command) < r.policy.LIMIT
            or set(command) & {2, 34, 35}
            or tok.eos_token_id != 2
        ):
            raise ValueError("Invalid teacher command")
        examples.append((prefix, work, command + [2]))
    return examples


def examples(training, mode):
    if mode not in ("empty", "work", "random", "reverse"):
        raise ValueError("Unknown work control")
    result = []
    for prompt, work, command in training:
        keep = [] if mode == "empty" else work[::-1] if mode == "reverse" else work
        result.append((prompt + keep + [35], command))
    return [result[i : i + 8] for i in range(0, len(result), 8)]


def train(engine, gg, cfg, inputs):
    import torch

    key = cfg["source"]
    kind = f.family(key)
    parent = f.r.b.load_adapter(gg, f.path(key), cfg["adapter"], cfg["width"])
    indices = sorted(set().union(*cfg["layers"].values()))
    # Probe only training prompts for exact restoration and reloaded predictions.
    probe = examples(inputs, "work")[0]
    batch = s.n.transfer.batch(probe, engine.tok.pad_token_id, "cuda")

    def measure():
        return s.n.forward(engine, batch)[0]

    initial = measure()
    with d.install(engine, parent):
        before = measure()
        anchors = p.capture(engine, p.encode(engine.tok, p.guards()), indices)
        if not torch.equal(before, measure()):
            raise ValueError("Guard capture changed output")
    edits = {}
    for k in arms(kind):
        torch.manual_seed(cfg["seed"])
        mode = k.split("-")[-1]
        layers = cfg["layers"]["random" if mode == "random" else "best"]
        guards = {i: anchors[i] for i in layers}
        options = {"layers": layers, "protected": True}
        print("Fitting", k, layers, flush=True)
        params, loss, ranks = p.update(
            engine, parent, options, examples(inputs, mode), guards
        )
        changed = []
        for i, ((x, y), (u, v)) in enumerate(zip(parent, params, strict=True)):
            if not y.equal(v):
                raise ValueError("Output factor changed")
            if not x.equal(u):
                changed.append(i)
        if changed != layers:
            raise ValueError("Unexpected edit support")
        with d.install(engine, params):
            trained = measure()
        path = f.path(k)
        path.parent.mkdir(parents=True, exist_ok=True)
        restored = d.export(gg, path, params)
        with d.install(engine, restored):
            if not torch.equal(trained, measure()):
                raise ValueError("Reload mismatch")
        if not torch.equal(initial, measure()):
            raise ValueError("Failed base rollback")
        with d.install(engine, parent):
            if not torch.equal(before, measure()):
                raise ValueError("Failed adapter rollback")
        edits[k] = {
            "sha256": checksum(path),
            "bytes": path.stat().st_size,
            "layers": changed,
            "ranks": list(ranks.values()),
            "loss": loss,
            "drift": p.drift(restored, parent, guards),
        }
    return edits


def validate(cfg, data):
    kind = f.family(cfg["source"])
    stats = data["work"]
    if (
        set(data["edits"]) != set(arms(kind))
        or len(data["work_digest"]) != 64
        or not 0 <= stats["closed"] + stats["early"] <= EXAMPLES
        or not 0 <= stats["capped"] <= EXAMPLES
        or not 0 <= stats["kept"] <= EXAMPLES * r.LIMIT
        or len({v["sha256"] for v in data["edits"].values()}) != 4
    ):
        raise ValueError("Unexpected recovery study")
    for k, item in data["edits"].items():
        expected = cfg["layers"]["random" if k.endswith("-random") else "best"]
        if (
            item["layers"] != expected
            or item["bytes"] != f.path(k).stat().st_size
            or item["bytes"] != f.path(cfg["source"]).stat().st_size
            or item["sha256"] != checksum(f.path(k))
            or len(item["ranks"]) != len(expected)
            or len(item["drift"]) != len(expected)
            or not all(0 < t <= 256 for t in item["ranks"])
            or len(item["loss"]) != cfg["steps"]
            or not all(
                x >= 0 and math.isfinite(x) for x in item["loss"] + item["drift"]
            )
        ):
            raise ValueError("Invalid recovery edit")


def fit(kind):
    import torch

    torch.set_num_threads(2)
    msg = json.load(sys.stdin)
    cfg = config(kind)
    record = msg["work"]
    if cfg != msg["config"] or digest(record) != msg["digest"]:
        raise ValueError("Stale work")
    with s.card_focus.deployed(f.MODELS[kind]) as (engine, gg), torch.no_grad():
        if checksum(f.model(cfg["source"])) != cfg["base"]:
            raise ValueError("Wrong deployment")
        inputs = targets(engine.tok, record)
        edits = train(engine, gg, cfg, inputs)
    data = {
        "edits": edits,
        "work": r.stats(record["output"], EXAMPLES),
        "work_digest": msg["digest"],
    }
    if config(kind) != cfg:
        raise ValueError("Inputs changed")
    validate(cfg, data)
    write(marker(kind), {"config": cfg, "data": data, "digest": digest(data)})


def checked(kind):
    doc = read(marker(kind))
    data = doc["data"]
    if doc["config"] != config(kind) or doc["digest"] != digest(data):
        raise ValueError("Changed command recovery")
    validate(doc["config"], data)
    return data


def job(kind):
    from campaign import Work

    return Work(
        "action-recovery-" + kind,
        marker(kind),
        ("python3", "-u", "memory_watch.py", "action_recovery.py", "generate", kind),
        (r.marker(kind), f.e.marker("teacher", "deliberating")),
    )


def first_actions(rows):
    groups = (Counter(), Counter())
    for q, rec in zip(g.panel(), rows, strict=True):
        choice = rec["actions"][0][0]
        if rec["uid"] != q["uid"] or choice not in (
            "facts",
            "web",
            "answer",
            "invalid",
            "cutoff",
        ):
            raise ValueError("Unexpected command or case")
        groups[int(q["need"] == "read")][choice] += 1
    return [
        count
        for group in groups
        for count in (
            group["facts"] + group["web"],
            group["answer"],
            group["invalid"] + group["cutoff"],
        )
    ]


def report():
    import layer_reserve as reserve

    fits, trials, first, reasoning = [], [], [], []
    for kind in f.MODELS:
        if not marker(kind).is_file():
            continue
        data = checked(kind)
        stats = data["work"]
        for k in arms(kind):
            edit = data["edits"][k]
            fits.append(
                row(
                    f.RECOVERY[k],
                    ", ".join(map(str, edit["layers"])),
                    f"{stats['kept'] / EXAMPLES:.1f}"
                    if not k.endswith("-empty")
                    else "0",
                    stats["capped"] if not k.endswith("-empty") else "–",
                    min(edit["ranks"]),
                    f"{max(edit['drift']):.2e}",
                    f"{mean(edit['loss'][:6]):.3f}",
                    f"{mean(edit['loss'][-6:]):.3f}",
                    f"{edit['bytes']:,}",
                )
            )
        for mode, limit in g.t.MODE.items():
            parent = a.source(kind)
            ready = [k for k in arms(kind) if g.marker(k, mode).is_file()]
            if not ready or not all(
                g.marker(k, mode).is_file() for k in ("teacher", parent)
            ):
                continue
            scores_by_key = {k: g.checked(k, mode)[0] for k in (parent, *ready)}
            original = scores_by_key[parent]["minimal"]
            teacher = g.checked("teacher", mode)[0]["minimal"]
            for k in (parent, *ready):
                name = kind.title() + ", original" if k == parent else f.RECOVERY[k]
                commands = read(g.marker(k, mode))["data"]["rows"]
                first.append(row(name, limit, *first_actions(commands)))
            for key in ready:
                scores = scores_by_key[key]
                passed = scores["minimal"]
                trials.append(
                    row(
                        f.RECOVERY[key],
                        limit,
                        len(scores["first"]),
                        len(passed),
                        len(original - passed),
                        len(passed - original),
                        len(scores["reading"]),
                        len(teacher & passed),
                        len(teacher - passed),
                    )
                )
        parent = a.source(kind)
        for key in arms(kind):
            if not all(reserve.marker(k).is_file() for k in (parent, "teacher", key)):
                continue
            base, ref, edited = (reserve.checked(k) for k in (parent, "teacher", key))
            for i, task in enumerate(("Pairs /112", "Games /24")):
                before, target, after = base[i], ref[i], edited[i]
                reasoning.append(
                    row(
                        f.RECOVERY[key],
                        task,
                        len(before),
                        len(after),
                        len(before - after),
                        len(after - before),
                        len(target & after),
                        len(target - after),
                    )
                )
    if not fits:
        return []
    matches = rule_matches(
        lessons(), f.e.questions(), read(f.e.SNAPSHOT), f.e.source_text
    )
    lines = [
        "### Can the student recover a teacher command after generating work?",
        "",
        f"Using the task generator's question metadata, source records and lookup rules reproduced {matches} of {EXAMPLES} command targets exactly. This check uses privileged information during the audit. A gain on these lessons alone cannot establish a benefit unique to the 120B teacher.",
        "",
        "The [four fits](ACTIVATIONS.md#can-the-student-recover-a-teacher-command-after-generating-work) share the same 192 training examples built from 24 verified teacher trajectories. The empty field omits the work. Reversal changes token order while keeping length fixed. Random sites use the original work. Kept averages the number of work tokens per prompt. Cropped counts prefixes longer than 128 tokens. Rank is the smallest protected input rank across the four layers. Drift is the largest relative change of the adapter output on those fixed inputs after reloading. Loss averages the first or last six batches. Different batches have different prompts.",
        "",
        "| Fit | Layers | Kept | Cropped /192 | Rank | Drift | First loss | Last loss | Adapter bytes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *fits,
        "",
    ]
    if trials:
        lines += [
            "The exported students start afresh on the independent catalog. First requires the correct tool and argument. Complete requires the right calls in order and the supported verdict. Lost and gained compare complete solutions against the same student's original adapter at the same allowance. Teacher counts compare the same task IDs under the same policy.",
            "",
            "| Fit | Tokens | First /120 | Complete /120 | Lost | Gained | Reading /24 | Teacher kept | Teacher missed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *trials,
            "",
            "Did the edit encourage search even when all the evidence was present? Each group counts first replies. Calls include incorrect arguments. Rejected includes invalid commands and timeouts. The first three columns after the allowance cover 120 tasks requiring a lookup. The last three cover 24 reading controls.",
            "",
            "| Fit | Tokens | Calls | Answers | Rejected | Unneeded calls | Reading answers | Reading rejected |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            *first,
            "",
        ]
    if reasoning:
        lines += [
            "The same exported files also face unaided reasoning pairs and games. Each pair requires two correct answers. Losses and gains use the student's original adapter. Teacher counts use the 120B reference on the same tasks.",
            "",
            "| Fit | Task | Before | After | Lost | Gained | Teacher kept | Teacher missed |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *reasoning,
            "",
        ]
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "fit"))
    parser.add_argument("kind", choices=f.MODELS)
    args = parser.parse_args()
    (fit if args.action == "fit" else generate)(args.kind)
