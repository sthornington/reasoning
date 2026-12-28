"""Transfer evidence sensitivity from an empty work field to a model-generated one."""

import argparse
import fcntl
import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

import action_bridge as a
import gate_prefix as replay
from binding_portable import checksum
from followups import row
from inquiry import write
from mac_core import verify_adapter
from skills_probe import digest
from width_study import read

f, g, policy = a.f, a.g, replay.policy
# Avoid padding every row to a single late outlier in the mapping pass.
LIMIT = 128


def marker(kind):
    return a.marker(kind).with_name("reasoned-action.json")


def arms(kind):
    return [k for k in f.REASONED if f.family(k) == kind]


def config(kind):
    return {
        **a.config(kind),
        "version_work": 1,
        "work_limit": LIMIT,
        "close": 35,
        "server": checksum(g.e.BINS / "llama-server"),
        "slots": g.e.pr.BATCH,
    }


def prompt_sequences(client, group):
    return encode_prompts(client, a.examples(group)[0])


def encode_prompts(client, rows):
    prompts = []
    for system, question in rows:
        ids = client.tokens(system + g.e.guidance(), question)
        if (
            ids[:2] != [1, 17]
            or ids[-4:] != [34, *policy.END]
            or len(ids) + policy.BUDGET >= g.e.pr.CONTEXT
        ):
            raise ValueError("Invalid work prompt")
        prompts.append(ids[:-3])
    return prompts


def capture(engine, group):
    return generate_work(engine, prompt_sequences(engine.client, group))


def generate_work(engine, prompts):
    output = []
    for i in range(0, len(prompts), engine.slots):
        current = prompts[i : i + engine.slots]
        raw = engine.complete(current, policy.CAP, cache_prompt=False)
        for result in raw:
            engine.decode(result, policy.CAP)
            work, state = replay.b.split(result["tokens"])
            output.append([work[:LIMIT], len(work), state])
    return {"inputs": digest(prompts), "output": output}


def check_work(items, count=36):
    if len(items) != count:
        raise ValueError("Missing work continuations")
    for seq, length, state in items:
        if (
            state not in ("closed", "early", "limit")
            or type(length) is not int
            or not 0 <= length <= policy.CAP
            or (length == policy.CAP) != (state == "limit")
            or len(seq) != min(length, LIMIT)
            or any(type(t) is not int or t < 0 or t in (2, 35) for t in seq)
        ):
            raise ValueError("Invalid work continuation")


def stats(items, count=36):
    check_work(items, count)
    return {
        "closed": sum(s == "closed" for _, _, s in items),
        "early": sum(s == "early" for _, _, s in items),
        "capped": sum(n > LIMIT for _, n, _ in items),
        "kept": sum(len(w) for w, _, _ in items),
    }


def batch(engine, group, record):
    return batch_prompts(engine, a.examples(group), record)


def batch_prompts(engine, examples, record):
    import torch

    prompts, labels = examples
    opening = g.e.pr.tokenize(engine.tok, prompts)["deliberating"]
    if digest(opening) != record["inputs"]:
        raise ValueError("llama.cpp and Torch input tokenizations differ")
    items = record["output"]
    check_work(items)

    def prepare(keep):
        rows = [
            p + (w if keep else []) + [35]
            for p, (w, _, _) in zip(opening, items, strict=True)
        ]
        lengths = [len(r) for r in rows]
        x = torch.tensor(
            [r + [engine.tok.pad_token_id] * (max(lengths) - len(r)) for r in rows],
            device="cuda",
        )
        return x, torch.tensor(lengths, device=x.device) - 1

    return prepare(True), prepare(False), labels


@contextmanager
def generator(cfg):
    k = cfg["source"]
    model, adapter = f.model(k), f.path(k)

    def verify():
        if checksum(model) != cfg["base"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Changed deployment")

    with Path(".local/gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        verify()
        with (
            open("/dev/null", "w") as log,
            g.e.server(
                model,
                str(g.e.BINS / "llama-server"),
                slots=cfg["slots"],
                log=log,
                context_per_slot=g.e.pr.CONTEXT,
                adapter=adapter,
            ) as client,
        ):
            g.e.pr.check_template(client)
            verify_adapter(client, adapter)
            engine = g.e.pr.Portable(client, cfg["slots"], "deliberating")
            yield engine
            verify_adapter(client, adapter)
        verify()


def generate(kind):
    cfg = config(kind)
    with generator(cfg) as engine:
        panels = {}
        for group in a.SETS:
            panels[group] = capture(engine, group)
            print(kind, group, stats(panels[group]["output"]), flush=True)
    # Release the server and lock before the Torch worker acquires them. Only
    # the stdin pipe carries temporary token IDs between the two processes.
    message = {"config": cfg, "panels": panels, "digest": digest(panels)}
    subprocess.run(
        ["./torch-run", "reasoned_action.py", "fit", kind],
        input=json.dumps(message).encode(),
        check=True,
    )
    checked(kind)


def fit(kind):
    import torch

    torch.set_num_threads(2)
    message = json.load(sys.stdin)
    cfg = config(kind)
    panels = message["panels"]
    if (
        cfg != message["config"]
        or list(panels) != list(a.SETS)
        or digest(panels) != message["digest"]
    ):
        raise ValueError("Wrong replay inputs")
    with a.s.card_focus.deployed(f.MODELS[kind]) as (engine, gg), torch.no_grad():
        if checksum(f.model(cfg["source"])) != cfg["base"]:
            raise ValueError("Unmatched checkpoint")
        data = a.experiment(
            engine,
            gg,
            cfg,
            panels={key: batch(engine, key, panels[key]) for key in a.SETS},
            files=arms(kind),
        )
    data["work"] = {key: stats(panels[key]["output"]) for key in a.SETS}
    data["work_digest"] = message["digest"]
    if cfg != config(kind):
        raise ValueError("Changed conditions")
    a.validate(cfg, data, files=arms(kind))
    write(marker(kind), {"config": cfg, "data": data, "digest": digest(data)})


def checked(kind):
    doc = read(marker(kind))
    data = doc["data"]
    if (
        doc["config"] != config(kind)
        or doc["digest"] != digest(data)
        or set(data["work"]) != set(a.SETS)
        or len(data["work_digest"]) != 64
        or any(
            not (
                0 <= v["early"] + v["closed"] <= 36
                and 0 <= v["capped"] <= 36
                and 0 <= v["kept"] <= 36 * LIMIT
            )
            for v in data["work"].values()
        )
    ):
        raise ValueError("Changed generated work study")
    a.validate(doc["config"], data, files=arms(kind))
    return data


def job(kind):
    from campaign import Work

    return Work(
        "reasoned-action-" + kind,
        marker(kind),
        ("python3", "-u", "memory_watch.py", "reasoned_action.py", "generate", kind),
        (a.marker(kind), replay.marker(a.source(kind))),
    )


def report():
    details, lines, comparisons = [], [], []
    for kind in f.MODELS:
        if not marker(kind).is_file():
            continue
        data = checked(kind)
        comparisons.extend(a.intervals(kind, data, arms(kind)))
        info = data["work"]
        closed = sum(v["closed"] for v in info.values())
        capped = sum(v["capped"] for v in info.values())
        used = sum(v["kept"] for v in info.values())
        previous = set(a.checked(kind)["selected"]["best"])
        selected = data["selected"]["best"]
        details.append(
            row(
                kind.title(),
                closed,
                capped,
                f"{used / 108:.1f}",
                ", ".join(map(str, selected)),
                len(previous & set(selected)),
            )
        )
        for key, label in [
            ("bare", "Generated work"),
            ("labelled", "Empty field"),
            ("best", "Selected activation"),
            ("random", "Random activation"),
            *((k, f.REASONED[k].split(", ")[1].capitalize()) for k in arms(kind)),
        ]:
            left, right = (data["measurements"][p][key] for p in a.SETS[1:])
            meta = data["edits"].get(key)
            lines.append(
                row(
                    kind.title(),
                    label,
                    *(
                        x + y
                        for x, y in zip(left["counts"], right["counts"], strict=True)
                    ),
                    left["all"] + right["all"],
                    f"{mean(left['weakest'] + right['weakest']):+.3f}",
                    f"{meta['changed']:,}" if meta else "–",
                    f"{meta['bytes']:,}" if meta else "–",
                )
            )
    if not details:
        return []
    return [
        "### Can the search signal be restored after the student generates work?",
        "",
        "We [changed the source of the correction](ACTIVATIONS.md#can-we-restore-search-after-the-student-generates-its-own-work). Both prompts now end in the same closing token. Closed counts natural closes before truncation in the 108 original runs. Cropped counts prefixes longer than 128 tokens. Average kept counts tokens per prompt. Shared counts layers selected by both this search and the earlier label experiment.",
        "",
        "| Width | Closed /108 | Cropped /108 | Average kept | Selected layers | Shared /4 |",
        "|---|---:|---:|---:|---|---:|",
        *details,
        "",
        "The two transfer panels combine 12 exhibits in opposite directions. All requires the right first token in every version of a triplet. The original model generated the same work for every intervention on a given prompt. Only the empty-field control omits this work. The single-prompt weight edits are reloaded before scoring. Their live tool trials regenerate work from scratch.",
        "",
        "| Width | Condition | Card /24 | Web /24 | Verdict /24 | All /24 | Margin | Changed | Adapter bytes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        *a.interval_table(comparisons),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "fit"))
    parser.add_argument("kind", choices=f.MODELS)
    args = parser.parse_args()
    (fit if args.action == "fit" else generate)(args.kind)
