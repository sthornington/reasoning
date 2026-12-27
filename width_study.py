"""Activation-guided physical MLP reductions on the dense single-pass checkpoints."""

import argparse
import json
import time

from activation_map import families, prepare
from conditional_width import ARMS as CONDITIONAL
from conditional_width import SIZE as CONDITIONAL_SIZE
from conditional_width import choose
from core_calibration import packed
from core_fit import assign, backbone_of, layers_of, ntext, recover
from depth_trial import panel
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import ROOT as INQUIRY
from inquiry import write
from loop_trial import examples
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import encode

ROOT = INQUIRY / "width"
SOURCE_WIDTH = 8352
WIDTHS = (5120, 6144, 4096, 7168, 3072)
METHODS = ("context", "energy", "shuffled", "random")
SEEDS = (1917, 7093)
DAMPING = 0.03


def parent(seed):
    return f"loop_repeat_{seed}"


def stats_path(seed):
    return LAB / f"width_stats_{seed}.pt"


def label(seed, width, method):
    return f"narrow_{seed}_{width}_{method}"


def read(path):
    return json.loads(path.read_text())


def contrast_energy(last):
    """Difference of the change near a threshold and changes on its two flanks."""
    x = last.float().reshape(-1, 3, 2, last.shape[-1])
    changes = x[:, :, 1] - x[:, :, 0]
    return (changes[:, 0] - changes[:, 1:].mean(1)).square().sum(0)


def calibrate(seed):
    import torch

    engine, identity = load_checked(parent(seed))
    layers = layers_of(engine)
    width = layers[0].mlp.down_proj.in_features
    if width != SOURCE_WIDTH or len(layers) != 26:
        raise ValueError("Unexpected architecture")
    # The additional evidence pairs contribute to the same moment as the controls.
    grams = [
        torch.zeros((width, width), dtype=torch.float32, device="cuda") for _ in layers
    ]
    interactions = torch.zeros((len(layers), width), device="cuda")
    groups = families("map")
    fit = [r for group in panel().values() for r in group] + examples("map")
    messages = [encode(engine.tok, r)[0] for r in fit]
    blocks = packed(engine.tok, "fit", 64)
    total = 0

    def forward(ids, lengths, paired=False):
        nonlocal total
        ids = ids.to("cuda")
        lengths = lengths.to("cuda")
        mask = torch.arange(ids.shape[1], device="cuda")[None, :] < lengths[:, None]
        locations = mask.flatten().nonzero().flatten()
        total += len(locations)

        def monitor(i):
            def collect(module, inputs):
                values = inputs[0].detach()
                used = values.reshape(-1, width).index_select(0, locations)
                grams[i].add_(torch.mm(used.T, used, out_dtype=torch.float32))
                if paired:
                    last = values[torch.arange(len(values), device="cuda"), lengths - 1]
                    interactions[i].add_(contrast_energy(last))

            return collect

        handles = [
            layer.mlp.down_proj.register_forward_pre_hook(monitor(i))
            for i, layer in enumerate(layers)
        ]
        try:
            backbone_of(engine)(input_ids=ids, use_cache=False)
        finally:
            for hook in handles:
                hook.remove()

    with torch.no_grad():
        for ids in blocks.split(16):
            forward(ids, torch.full((len(ids),), ids.shape[1]))
        print("Packed tokens", total, flush=True)
        for j in range(0, len(messages), 16):
            rows = messages[j : j + 16]
            size = max(map(len, rows))
            forward(
                torch.tensor(
                    [x + [engine.tok.pad_token_id] * (size - len(x)) for x in rows]
                ),
                torch.tensor(list(map(len, rows))),
            )
        for i in range(0, len(groups), 4):
            data = prepare(engine, groups[i : i + 4])
            forward(data["ids"], data["last"] + 1, True)
    if not torch.isfinite(interactions).all() or not (interactions.sum(1) > 0).all():
        raise ValueError("Invalid calibration")
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Calibration changed parameters")
    meta = {
        "parent": identity,
        "tokens": total,
        "pairs": len(groups),
        "calibration": digest((fit, groups)),
        "seed": seed,
    }
    path = stats_path(seed)
    tmp = path.with_suffix(".tmp")
    print("Saving calibration", meta, flush=True)
    torch.save(
        {
            "grams": [g.cpu() for g in grams],
            "contrast": interactions.cpu(),
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)
    write(ROOT / str(seed) / "calibration.json", meta)


def select(energy, contrast, width, method, seed):
    import torch

    if not 0 < width <= len(energy) or contrast.shape != energy.shape:
        raise ValueError("Channel dimensions")
    if method in ("random", "shuffled"):
        permutation = torch.randperm(
            len(energy), generator=torch.Generator().manual_seed(seed)
        ).to(energy.device)
        if method == "random":
            return permutation[:width].sort().values
        contrast = contrast[permutation]
    if method == "energy":
        return energy.topk(width).indices.sort().values
    if method not in ("context", "shuffled"):
        raise ValueError(method)
    special = contrast.topk(width // 4).indices
    score = energy.clone()
    score[special] = -torch.inf
    common = score.topk(width - len(special)).indices
    return torch.cat([common, special]).sort().values


def narrow(seed, width, method, *, profile=None, name=None):
    import torch

    engine, identity = load_checked(parent(seed))
    source = ntext(engine)
    data = torch.load(
        stats_path(seed), map_location="cpu", weights_only=True, mmap=True
    )
    if (
        data["meta"] != read(ROOT / str(seed) / "calibration.json")
        or data["meta"]["parent"] != identity
    ):
        raise ValueError("Changed fit")
    model = backbone_of(engine)
    widths = profile if profile is not None else [width] * len(layers_of(engine))
    if round(sum(widths) / len(layers_of(engine))) != width or (
        profile is not None and not name
    ):
        raise ValueError("Widths do not match the declared budget or export name")
    overlaps = []
    t = time.monotonic()
    with torch.no_grad():
        for i, (layer, gram, contrast, size) in enumerate(
            zip(layers_of(engine), data["grams"], data["contrast"], widths, strict=True)
        ):
            if size == SOURCE_WIDTH:
                overlaps.append(size)
                continue
            gram = gram.to("cuda")
            down = layer.mlp.down_proj.weight
            norm = down.float().square().sum(0)
            energy = norm * gram.diagonal()
            if method in CONDITIONAL:
                if size not in (CONDITIONAL_SIZE, 3072) or profile is not None:
                    raise ValueError("Expected a uniform conditional reduction")
                keep = choose(down, gram, size, DAMPING, method, seed * 100 + i)
            else:
                keep = select(
                    energy, contrast.to("cuda") * norm, size, method, seed * 100 + i
                )
            indices = energy.topk(size).indices
            overlaps.append(torch.isin(keep, indices).sum().item())
            fixed = recover(down, gram, keep, DAMPING)
            if not torch.isfinite(fixed).all():
                raise RuntimeError("Nonfinite reconstruction")
            assign(
                layer,
                (
                    layer.mlp.gate_proj.weight.index_select(0, keep),
                    layer.mlp.up_proj.weight.index_select(0, keep),
                    fixed,
                ),
            )
            if i % 5 == 0:
                print("Block", i, "seconds", round(time.monotonic() - t, 2), flush=True)
    engine.model.config.intermediate_size = model.config.intermediate_size = width
    if profile is not None:
        engine.model.config.ffn_widths = model.config.ffn_widths = list(widths)
    expected = source - 3 * model.config.hidden_size * sum(
        SOURCE_WIDTH - n for n in widths
    )
    if ntext(engine) != expected:
        raise RuntimeError("Parameter count mismatch")
    name = name or label(seed, width, method)
    dest = LAB / name
    tmp = LAB / (name + ".partial")
    tmp.mkdir(exist_ok=True)
    store(engine, tmp)
    meta = {
        "parent": identity,
        "method": method,
        "width": width,
        "seed": seed,
        "damping": DAMPING,
        "overlap": sum(overlaps) / sum(widths),
        "parameters": expected,
        "base_parameters": source,
    }
    if profile is not None:
        meta["ffn_widths"] = list(widths)
    write(tmp / "width.json", meta)
    tmp.rename(dest)
    write(ROOT / name / "export.json", {**meta, **read(dest / "export.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", choices=SEEDS, type=int)
    parser.add_argument("width", type=int, choices=WIDTHS, nargs="?")
    parser.add_argument("method", choices=METHODS + CONDITIONAL, nargs="?")
    args = parser.parse_args()
    if args.width is None:
        calibrate(args.seed)
    elif args.method is None:
        parser.error("Width requires method")
    else:
        narrow(args.seed, args.width, args.method)
