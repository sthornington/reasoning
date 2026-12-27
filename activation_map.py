"""Causal map of a decision. Matched numerical changes either cross the threshold or stay on one side."""

import argparse
import json
import random
import statistics
from contextlib import contextmanager

from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint
from inquiry import ROOT, RULE, write
from skills_probe import LAB, digest, load_engine
from transfer import encode

TARGET = "iq_program_1917"
OUT = ROOT / "activation"
SEEDS = {"map": 824271, "replicate": 212951, "holdout": 541079}
SIZES = {"map": 12, "replicate": 24, "holdout": 48}
DONORS = (1, 0, 3, 2, 5, 4)


def families(split, wording="familiar"):
    rng = random.Random(SEEDS[split])

    def word():
        return "".join(
            rng.choice("bcdfghklmnprstvz") + rng.choice("aeiou") for _ in range(4)
        ).title()

    data = []
    for i in range(SIZES[split]):
        # Both interventions move one tens digit by two. Units and sequence lengths are unchanged.
        center = rng.randint(4, 6) * 10 + rng.randrange(10)
        values = [(center + k, center + d) for d in (0, -20, 20) for k in (-10, 10)]
        org, series = word(), word()
        report, foil = rng.sample(range(101, 990), 2)
        old, x, y = rng.sample(range(21, 91), 3)
        large = i % 2 == 0
        location, item, metric, direction = (
            ("store", "display", "brightness", "larger")
            if large
            else ("depot", "scanner", "latency", "smaller")
        )
        mode, other = rng.sample(
            ("day", "night") if large else ("wired", "wireless"), 2
        )
        order = rng.randrange(2)
        group = []
        for a, b in values:
            phrase = {
                "familiar": "Correction replaces A with",
                "variant": "Correction to A, use",
                "novel": "A was remeasured and now reads",
            }[wording]
            lines = [
                f"{series} report {report}, {mode} mode. {metric.title()} A {old}, B {b}. {phrase} {a}.",
                f"{series} report {foil}, {other} mode. {metric.title()} A {x}, B {y}.",
            ]
            if order:
                lines.reverse()
            question = (
                f"Choose A or B for {location} {org}. Which {item} has {direction} {metric} under {mode} conditions? Include the report number.\n"
                f"Retrieved records\n{org} {location} uses {series} as its test series.\n"
                + "\n".join(lines)
                + "\nSearches left: 0."
            )
            choice = "A" if (a > b) == large else "B"
            group.append(
                {
                    "system": RULE,
                    "user": question,
                    "gold": f"{choice} {report}",
                    "a": a,
                    "b": b,
                }
            )
        data.append(group)
    return data


def prepare(engine, groups):
    import torch

    seqs, positions, signs = [], [], []
    for group in groups:
        texts = [encode(engine.tok, row)[0] for row in group]
        for left, right in zip(texts[::2], texts[1::2], strict=True):
            changed = [
                j for j, (x, y) in enumerate(zip(left, right, strict=True)) if x != y
            ]
            assert len(changed) == 1
            positions.extend(changed * 2)
        assert len(set(positions[-6:])) == 1
        assert (
            len({tuple(s[positions[-1]] for s in texts[j : j + 2]) for j in (0, 2, 4)})
            == 1
        )
        seqs.extend(texts)
        signs.append(1 if group[0]["gold"].startswith("A") else -1)
    width = max(map(len, seqs))

    def ints(data):
        return torch.tensor(data, dtype=torch.long, device="cuda")

    return {
        "ids": ints([s + [engine.tok.pad_token_id] * (width - len(s)) for s in seqs]),
        "last": ints([len(s) - 1 for s in seqs]),
        "source": ints(positions),
        "signs": ints(signs),
        "donor": ints([6 * i + j for i in range(len(groups)) for j in DONORS]),
    }


def modules(engine):
    for i, layer in enumerate(layers_of(engine)):
        yield f"{i}.attn", layer.self_attn.o_proj
        yield f"{i}.mlp", layer.mlp.down_proj


def forward(engine, batch):
    import torch

    hidden = backbone_of(engine)(
        input_ids=batch["ids"], use_cache=False
    ).last_hidden_state
    last = hidden[torch.arange(len(hidden), device=hidden.device), batch["last"]]
    # The trained first answer tokens include their leading space.
    tok = [engine.tok.encode(" " + x, add_special_tokens=False) for x in "AB"]
    assert all(len(x) == 1 for x in tok)
    logits = engine.model.lm_head(last).float()
    a, b = [x[0] for x in tok]
    return (
        (logits[:, a] - logits[:, b]).reshape(-1, 6),
        logits.argmax(-1).reshape(-1, 6),
        (a, b),
    )


@contextmanager
def swap(module, batch, where="all", channels=None):
    import torch

    def alter(x):
        y = x.index_select(0, batch["donor"])
        if where != "all":
            pos = torch.arange(x.shape[1], device=x.device)[None, :]
            src = batch["source"][:, None]
            dst = batch["last"][:, None]
            mask = {
                "digit": pos == src,
                "later": (pos > src) & (pos < dst),
                "readout": pos == dst,
                "before": pos < src,
            }[where]
            y = torch.where(mask.unsqueeze(-1), y, x)
        if channels is not None:
            z = x.clone()
            z[:, :, channels] = y[:, :, channels]
            return z
        return y

    if channels is None:
        h = module.register_forward_hook(lambda mod, args, out: alter(out))
    else:
        h = module.register_forward_pre_hook(lambda mod, args: (alter(args[0]),))
    try:
        yield
    finally:
        h.remove()


def measure(original, patched, signs):
    # Signed loss of support for each recipient's original answer. Positive means movement toward the other choice.
    signed = signs[:, None] * original.new_tensor([1, -1])
    # Keep the axis fixed for both no-flip baselines. This subtracts a linear response to A.
    base = original[:, :2] * signed
    across = patched[:, :2] * signed
    delta = (original - patched).reshape(-1, 3, 2) * signed[:, None, :]
    cross = delta[:, 0].mean(1)
    same = delta[:, 1:].mean((1, 2))
    # B below both measurements implies the high-A choice for both. B above implies the reverse.
    expected = signs[:, None] * original.new_tensor([-1, -1, 1, 1])
    return {
        "cross": cross.tolist(),
        "same": same.tolist(),
        "contrast": (cross - same).tolist(),
        "flipped": ((base > 0) & (across < 0)).sum(1).tolist(),
        "control_flips": (
            (original[:, 2:] * expected > 0) & (patched[:, 2:] * expected < 0)
        )
        .sum(1)
        .tolist(),
    }


def stats(rows):
    values = rows["contrast"]
    rng = random.Random(55141)
    means = sorted(
        statistics.fmean(rng.choices(values, k=len(values))) for _ in range(1000)
    )
    return {
        **{k: statistics.fmean(rows[k]) for k in ("cross", "same", "contrast")},
        "interval": [means[24], means[974]],
        "flips": sum(rows["flipped"]),
        "control_flips": sum(rows["control_flips"]),
    }


def compare(engine, batches, module, where="all", channels=None):
    data = {}
    for batch, baseline in batches:
        with swap(module, batch, where, channels):
            patched = forward(engine, batch)[0]
        for k, v in measure(baseline, patched, batch["signs"]).items():
            data.setdefault(k, []).extend(v)
    return data


def baselines(engine, split, wording="familiar"):
    import torch

    items = families(split, wording)
    batches = []
    clean, free = [], []
    for i in range(0, len(items), 12):
        batch = prepare(engine, items[i : i + 12])
        original, ids, (a, b) = forward(engine, batch)
        signs = batch["signs"][:, None] * original.new_tensor([1, -1])
        clean.extend((original[:, :2] * signs).tolist())
        free.extend((ids[:, :2] == torch.where(signs > 0, a, b)).tolist())
        batches.append((batch, original))
    return batches, {"digest": digest(items), "margins": clean, "first_token": free}


def run(engine):
    import torch

    fingerprint0 = fingerprint(engine.model)
    assert (
        fingerprint0 == json.loads((LAB / TARGET / "export.json").read_text())["digest"]
    )
    blocks = dict(modules(engine))
    batches, base = baselines(engine, "map")
    print(
        "Baseline",
        sum(all(v) for v in base["first_token"]),
        len(base["first_token"]),
        flush=True,
    )
    write(OUT / "baseline.json", base)
    observations = {}
    for key, module in blocks.items():
        r = compare(engine, batches, module)
        observations[key] = r
        print(key, round(statistics.fmean(r["contrast"]), 4), flush=True)
    order = sorted(
        observations, key=lambda k: -statistics.fmean(observations[k]["contrast"])
    )
    winner = order[0]
    other = next(k for k in order if k.split(".")[1] != winner.split(".")[1])
    quiet = min(order, key=lambda k: abs(statistics.fmean(observations[k]["contrast"])))
    selection = [winner, other, quiet]
    write(
        OUT / "map.json",
        {
            "model": fingerprint0,
            "baseline": base,
            "rows": observations,
            "selection": selection,
        },
    )
    print("Locked", selection, flush=True)
    for wording in ("familiar", "variant"):
        batches, base = baselines(engine, "replicate", wording)
        results = {}
        for key in selection:
            for region in (
                ("all", "digit", "later", "readout", "before")
                if key == winner
                else ("all",)
            ):
                values = compare(engine, batches, blocks[key], region)
                if region == "before":
                    assert not any(values["contrast"])
                results[f"{key}.{region}"] = values
                print(wording, key, region, stats(values), flush=True)
        for batch, initial in batches:
            assert torch.equal(initial, forward(engine, batch)[0])
        write(
            OUT / (wording + ".json"),
            {"baseline": base, "rows": results, "selection": selection},
        )
    assert fingerprint(engine.model) == fingerprint0


if __name__ == "__main__":
    import torch
    from transformers.utils import logging

    logging.set_verbosity_error()
    argparse.ArgumentParser(description=__doc__).parse_args()
    with torch.inference_mode():
        run(load_engine(TARGET))
