"""Swap only the programmed gate or clue channels at the last prompt position."""

import math
from contextlib import ExitStack

import rule_invariant as m
import rule_rewrite as w
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

f, r, t, p = m.f, m.r, m.t, m.p
DONE = r.ROOT / "transplants.json"
MODELS = (f.BOTH, *m.FILES)
PANELS = {"Development": w.s, "Replication": w}
MASKS = {"Equivalent": 4, "Reverse clues": 2, "Reverse rule": 1}
PATHS = {"Instruction": (0,), "Clues": (1,), "Both": (0, 1)}


def config():
    cfg, files = m.verified()
    boot = read(f.g.DONE)["data"]["channels"]
    p.spans(boot["block"], boot["ids"])
    return {
        "parent": cfg["parent"],
        "recipient": cfg["recipient"],
        "files": {f.BOTH: cfg["control"], **{k: v["sha256"] for k, v in files.items()}},
        "panels": {name: panel.TOKENS for name, panel in PANELS.items()},
        "selection": digest(boot),
        "layer": p.LAYER,
        "swap": 1,
    }, boot["ids"]


def cases(panel):
    qs = [q for i, q in enumerate(panel.questions()) if i % 12 < 8]
    if len(qs) != 96:
        raise ValueError("Unexpected panel layout")
    for i, q in enumerate(qs):
        for mask in MASKS.values():
            donor = qs[i ^ mask]
            if f.names.roles(q.prompt) != f.names.roles(donor.prompt) or (
                q.answer == donor.answer
            ) != (mask == 4):
                raise ValueError("Mismatched donor")
    return qs


def payload(engine, panel):
    import torch

    qs = cases(panel)
    lookup = panel.verified(read(panel.INPUTS))[w.s.SHORT]
    seqs = [lookup[r.live.DIRECT, q.prompt] for q in qs]
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x, device="cuda") for x in seqs],
        batch_first=True,
        padding_value=engine.tok.pad_token_id,
    )
    pos = (
        torch.arange(len(qs), device=ids.device),
        ids.new_tensor([len(s) - 1 for s in seqs]),
    )
    names = [
        engine.tok.encode(" " + name, add_special_tokens=False)[0] for name in r.NAMES
    ]
    if len(set(names)) != len(names):
        raise ValueError("Ambiguous initial token")
    good = ids.new_tensor([names[r.NAMES.index(q.answer)] for q in qs])
    return (ids, pos), torch.stack((good, good[pos[0] ^ 1]), dim=1)


def exchange(pos, channels, mask):
    if mask not in (0, *MASKS.values()):
        raise ValueError("Unknown donor")

    def hook(module, args, out):
        selected = out[pos]
        changed = out.clone()
        rows = selected.clone()
        rows[:, channels] = selected[pos[0] ^ mask][:, channels]
        changed[pos] = rows
        return changed

    return hook


def scan(engine, body, batch, channels):
    import torch

    inputs, labels = batch
    mlp = body.layers[p.LAYER].mlp
    branches = mlp.gate_proj, mlp.up_proj

    def run(mask, which):
        with ExitStack() as hooks:
            for branch in which:
                hook = exchange(inputs[1], channels, mask)
                hooks.callback(branches[branch].register_forward_hook(hook).remove)
            return f.s.x.forward(body, inputs)

    hidden = run(0, ())
    if not torch.equal(hidden, run(0, PATHS["Both"])):
        raise ValueError("A self swap changed the residual")
    results = {"Base": m.g.margins(engine, hidden, labels)}
    for label, mask in MASKS.items():
        results[label] = {
            key: m.g.margins(engine, run(mask, which), labels)
            for key, which in PATHS.items()
        }
    if not torch.equal(hidden, run(0, ())):
        raise ValueError("Transplant rollback failed")
    return results


def experiment(engine, gg, body, channels):
    import bit_tensors

    batches = {label: payload(engine, panel) for label, panel in PANELS.items()}

    def baseline():
        return {
            k: m.g.margins(engine, f.s.x.forward(body, x), y)
            for k, (x, y) in batches.items()
        }

    before = baseline()
    results = {}
    for k in MODELS:
        reader = gg.GGUFReader(str(t.path(k)))
        tensors = tuple(bit_tensors.decode(v, "cuda") for v in p.values(reader))
        with t.rollback(engine):
            t.core.assign(body.layers[p.LAYER], tensors)
            results[k] = {
                name: scan(engine, body, batch, channels)
                for name, batch in batches.items()
            }
        if baseline() != before:
            raise ValueError("Original margins did not return")
        print(k, "swaps verified", flush=True)
    return results


def validate(data):
    if set(data) != set(MODELS):
        raise ValueError("Missing model")
    for scores in data.values():
        if set(scores) != set(PANELS):
            raise ValueError("Missing panel")
        for panel in scores.values():
            if set(panel) != {"Base", *MASKS}:
                raise ValueError("Missing change")
            values = [panel["Base"]]
            for k in MASKS:
                if set(panel[k]) != set(PATHS):
                    raise ValueError("Missing path")
                values.extend(panel[k].values())
            if any(len(v) != 96 or not all(map(math.isfinite, v)) for v in values):
                raise ValueError("Incomplete transplant")


def checked():
    doc = read(DONE)
    if doc["config"] != config()[0] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed transplant record")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "rule-transplant",
        DONE,
        ("./torch-run", "rule_transplant.py"),
        (m.DONE, w.INPUTS, w.s.INPUTS),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, channels = config()

    def check():
        f.s.check_files(cfg)
        if any(checksum(t.path(k)) != sha for k, sha in cfg["files"].items()):
            raise ValueError("Changed model")

    check()
    with (
        torch.no_grad(),
        card_focus.deployed(t.b.SOURCE) as (engine, gg),
        f.s.recipient(engine, gg) as body,
    ):
        data = experiment(engine, gg, body, channels)
    check()
    if config()[0] != cfg:
        raise ValueError("Changed intervention")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
