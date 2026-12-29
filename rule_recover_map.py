"""Locate surviving feed-forward outputs that recover complete verified responses."""

import math
import random
import sys
from contextlib import ExitStack, contextmanager
from statistics import mean

import block_response as base
import layer_trial
import norm_transfer as nt
import rule_sequence_larger as large
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

inputs = large.s.inputs
ROOT = large.ROOT / "recover"
SEED = 985167
METHODS = ("mapped", "random", "spread")
BASES = tuple(large.ARMS)
HIDDEN, WIDTH = 3072, 8448


def folder(k):
    if k not in BASES:
        raise ValueError("Unknown reduced file")
    return ROOT / k


def marker(k):
    return folder(k) / "map.json"


def job(k):
    from campaign import Work

    return Work(
        "rule-recover-map-" + k,
        marker(k),
        ("./torch-run", "rule_recover_map.py", k),
        (large.TEST, inputs.DONE),
    )


def config(k):
    folder(k)
    files = read(large.DONE)
    test = read(large.TEST)
    doc = read(inputs.DONE)
    if (
        files["digest"] != digest(files["files"])
        or test["digest"] != digest(test["data"])
        or test["export"] != digest(files)
        or doc["digest"] != digest(doc["data"])
    ):
        raise ValueError("Unverified deployment or prompts")
    inputs.validate(doc["data"])
    original = files["config"]
    dropped = original["layouts"][k]
    if len(set(dropped)) != large.ARMS[k] or not set(dropped) < set(range(26)):
        raise ValueError("Wrong depth")
    return {
        "version": 1,
        "seed": SEED,
        "parent": original["source"],
        "model": files["files"][k]["sha256"],
        "native": test["digest"],
        "examples": doc["digest"],
        "keep": [j for j in range(26) if j not in dropped],
    }


def tensors(gg, k, cfg):
    import numpy as np

    src, info = layer_trial.file_info(layer_trial.INTACT)
    if cfg["parent"] != info["sha256"]:
        raise ValueError("Changed intact model")
    full = base.decode(gg, src, cfg["parent"])
    if checksum(large.path(k)) != cfg["model"]:
        raise ValueError("Wrong file")
    subset = {t.name: t for t in gg.GGUFReader(str(large.path(k))).tensors}
    expected = base.tensors.native_names()
    if set(full) != set(expected) or len(subset) != 2 + 9 * len(cfg["keep"]):
        raise ValueError("Wrong tensor inventory")
    for name, t in subset.items():
        chunks = name.split(".")
        if chunks[0] == "blk":
            chunks[1] = str(cfg["keep"][int(chunks[1])])
        u = full[".".join(chunks)]
        if (
            u.tensor_type != t.tensor_type
            or not np.array_equal(u.shape, t.shape)
            or not np.array_equal(u.data, t.data)
        ):
            raise ValueError("A surviving tensor changed")
    return full


def rebuild(k, cfg):
    """One in-memory model serves as donor and as the exact tensor subset."""
    gg = base.tensors.library()
    book = tensors(gg, k, cfg)
    return load_deployed(gg, book)


def load_deployed(gg, book):
    import torch

    engine, _ = base.load_checked(base.b.o.t.SOURCE)
    engine.model.requires_grad_(False).eval()
    params = dict(engine.model.named_parameters())
    names = base.tensors.native_names()
    if set(names.values()) != set(params):
        raise ValueError("Unexpected architecture")
    blocks = []
    with torch.no_grad():
        for i in range(26):
            keys = base.b.f.o.names(i)
            trio = tuple(base.tensors.decode(book[n], "cuda") for n in keys)
            if [tuple(v.shape) for v in trio] != [(WIDTH, HIDDEN)] * 2 + [
                (HIDDEN, WIDTH)
            ]:
                raise ValueError("Changed channels")
            blocks.append(trio)
        for key, name in names.items():
            if ".ffn_" not in key or ".ffn_norm." in key:
                w = params[name]
                w.copy_(base.tensors.decode(book[key], "cuda").reshape_as(w))
        base.core.restore(engine, blocks)
    return engine, gg


@contextmanager
def reduced(engine, keep):
    import torch

    body = base.core.backbone_of(engine)
    original = body.layers
    n = body.config.num_hidden_layers
    if (
        n != len(original)
        or list(keep) != sorted(set(keep))
        or not set(keep) < set(range(n))
    ):
        raise ValueError("Invalid layout")
    try:
        body.layers = torch.nn.ModuleList([original[i] for i in keep])
        body.config.num_hidden_layers = len(keep)
        yield
    finally:
        body.config.num_hidden_layers = n
        body.layers = original


def offsets(lengths):
    """Shift by two rows within a skill, keeping the current prediction index causal."""
    if len(lengths) < 4 or min(lengths) <= 1:
        raise ValueError("Need other examples")
    starts = [sum(lengths[:i]) for i in range(len(lengths))]
    result = []
    for i, n in enumerate(lengths):
        alt = (i + 2) % len(lengths)
        result.extend(starts[alt] + min(j, lengths[alt] - 1) for j in range(n))
    return result


def replacement(old, same, other):
    delta = same.float() - old.float()
    shifted = other.float() - old.float()
    length = shifted.norm(dim=-1, keepdim=True)
    scale = delta.norm(dim=-1, keepdim=True)
    if ((length == 0) & (scale > 0)).any():
        raise ValueError("Unmatched control displacement")
    return (old.float() + shifted * (scale / length.clamp_min(1e-12))).to(old)


def choose(costs, first):
    n = len(costs)
    if n < 16 or not 0 <= first <= n - 8 or not all(math.isfinite(c) for c in costs):
        raise ValueError("Invalid causal map")
    if any(c != 0 for c in costs[:first]):
        raise ValueError("An intervention before the first cut changed the loss")
    rng = random.Random(SEED)
    best, other = [], []
    for j in range(4):
        band = list(
            range(first + (n - first) * j // 4, first + (n - first) * (j + 1) // 4)
        )
        best.append(max(band, key=costs.__getitem__))
        other.append(rng.choice([i for i in band if i != best[-1]]))
    return {
        "mapped": best,
        "random": other,
        "spread": [round(i * (n - 1) / 15) for i in range(16)],
    }


def first_gap(keep):
    return next(i for i, original in enumerate(keep) if i != original)


def measures(split, count):
    if set(split) != set(inputs.KINDS):
        raise ValueError("Missing skill")
    gains, separate = [], []
    for j in range(count):
        rows = []
        for kind in inputs.KINDS:
            entry = split[kind]
            if len(entry["effects"]) != count or any(
                len(v) != 2 for v in entry["effects"]
            ):
                raise ValueError("Missing intervention")
            a, b = entry["effects"][j]
            c = entry["loss"]
            if not all(0 <= x < math.inf for x in (c, a, b)):
                raise ValueError("Invalid cost")
            rows.append((c - a, b - a))
        gains.append(mean(min(pair) for pair in rows))
        separate.append([mean(col) for col in zip(*rows, strict=True)])
    return gains, separate


def checked(k):
    doc = read(marker(k))
    data = doc["data"]
    cfg = config(k)
    if (
        doc["digest"] != digest(data)
        or doc["config"] != cfg
        or len(data["splits"]) != 2
    ):
        raise ValueError("Edited intervention record")
    scores = [measures(split, len(cfg["keep"])) for split in data["splits"]]
    if data["sites"] != choose(scores[0][0], first_gap(cfg["keep"])):
        raise ValueError("Changed placement")
    return data, scores


def scan(engine, keep, rows, native):
    """Patch one site in a fresh forward pass for each condition."""
    import torch
    import torch.nn.functional as F

    batch = nt.transfer.batch(
        [(p, t) for _, p, t in rows], engine.tok.pad_token_id, "cuda"
    )
    ids, pos, labels = batch[1]
    lengths = [len(t) for _, _, t in rows]
    shift = torch.tensor(offsets(lengths), device=ids.device)
    layers = [base.core.layers_of(engine)[i].mlp.down_proj for i in keep]

    def capture(dst, i):
        def hook(module, args, output):
            dst[i] = output[ids, pos].clone()

        return hook

    def change(values):
        def hook(module, args, output):
            out = output.clone()
            out[ids, pos] = values
            return out

        return hook

    def observe(dst=None):
        with ExitStack() as stack:
            if dst is not None:
                for j, layer in enumerate(layers):
                    stack.enter_context(layer.register_forward_hook(capture(dst, j)))
            logits = nt.forward(engine, batch)[0]
        loss = F.cross_entropy(logits, labels, reduction="none")
        cost = torch.stack([s.mean() for s in loss.split(lengths)]).mean()
        return cost, logits.argmax(1), loss

    donor, current = {}, {}
    original = observe(donor)
    with reduced(engine, keep):
        baseline = observe(current)
        effects = []
        for i, layer in enumerate(layers):
            aligned = donor[i]
            if i < first_gap(keep) and not torch.equal(aligned, current[i]):
                raise ValueError("Earlier activation changed")
            control = replacement(current[i], aligned, aligned[shift])
            trials = []
            for patch in (aligned, control):
                with layer.register_forward_hook(change(patch)):
                    trials.append(observe()[0])
            effects.append(torch.stack(trials))
        final = observe()
        if not all(torch.equal(a, b) for a, b in zip(baseline, final, strict=True)):
            raise ValueError("Intervention rollback failed")
    if not all(torch.equal(a, b) for a, b in zip(original, observe(), strict=True)):
        raise ValueError("Depth rollback failed")
    target = [q for row in native for q in row]
    if len(target) != len(labels):
        raise ValueError("Misaligned native controls")
    return {
        "loss": float(baseline[0]),
        "parent": float(original[0]),
        "effects": torch.stack(effects).tolist(),
        "positions": len(target),
        "agree": sum(
            v[0] == token for v, token in zip(target, baseline[1].tolist(), strict=True)
        ),
        "loss_error": mean(
            abs(v[2] - loss)
            for v, loss in zip(target, baseline[2].tolist(), strict=True)
        ),
    }


def run(k):
    import torch

    torch.set_num_threads(3)
    cfg = config(k)
    panels = inputs.checked()
    native = read(large.TEST)["data"][k][0]
    large.s.validate(panels[0] + panels[1], native)
    engine, _ = rebuild(k, cfg)
    fp = base.fingerprint(engine.model)
    result = {"splits": []}
    with torch.no_grad():
        for j, panel in enumerate(panels):
            group = {}
            for kind in inputs.KINDS:
                indices = [i for i, row in enumerate(panel) if row[0] == kind]
                group[kind] = scan(
                    engine,
                    cfg["keep"],
                    [panel[i] for i in indices],
                    [native[j * len(panel) + i] for i in indices],
                )
                v = group[kind]
                print(
                    "Checked",
                    k,
                    j,
                    kind,
                    v["agree"],
                    v["positions"],
                    round(v["loss"], 4),
                )
            result["splits"].append(group)
            gains, _ = measures(group, len(cfg["keep"]))
            if not j:
                result["sites"] = choose(gains, first_gap(cfg["keep"]))
                print("Locked", result["sites"])
            print(
                "Mean changes",
                {
                    name: round(mean(gains[i] for i in ids), 5)
                    for name, ids in result["sites"].items()
                },
            )
    if (
        base.fingerprint(engine.model) != fp
        or cfg != config(k)
        or checksum(large.path(k)) != cfg["model"]
    ):
        raise ValueError("Repair changed the source")
    write(marker(k), {"config": cfg, "data": result, "digest": digest(result)})
    checked(k)


if __name__ == "__main__":
    run(sys.argv[1])
