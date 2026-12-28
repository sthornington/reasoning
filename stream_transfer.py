"""Apply one calibrated FFN cut and three repairs to distinct BF16 models."""

import argparse
import math
from contextlib import contextmanager

import core_fit as core
import order_checkpoint as checkpoints
import paired_stream as p
import stream_balance as bal
import stream_geometry as geom
from binding_portable import checksum
from download import MODELS
from followups import row
from infer import Student
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = p.f.ROOT / "stream-transfer"
SIZES = {"student": (3072, 9216), "middle": (4096, 14336), "dense": (5120, 16384)}
LABELS = {"student": "3B", "middle": "8B", "dense": "14B"}
NAMES = {
    "intact": "Original",
    "random": "Random cut",
    "cut": "Selected cut",
    "common": "Pair average",
    "change": "Change only",
    "both": "Full fit",
}
SEED = 531499
CODES = "c3a4e19defbc8818279699c98e8c727d49ea1fe0ca928945384cc6fb85c08c12"


def marker(role):
    if role not in SIZES:
        raise ValueError("Unknown role")
    return ROOT / role / "complete.json"


def path(role, arm):
    return marker(role).with_name(arm + ".pt")


def config(role):
    hidden, width = SIZES[role]
    return {
        "version": 1,
        "checkpoint": list(MODELS[role]),
        "layers": checkpoints.DEPTH[role],
        "hidden": hidden,
        "width": width,
        "keep": width * 3 // 4,
        "seed": SEED,
        "tokens": CODES,
        "rank": p.d.RANK,
        "alpha": p.d.ALPHA,
        "gain": p.GAIN,
        "ridge": p.RIDGE,
    }


def batches(engine):
    data = p.encode(engine)
    data["direct"] = bal.direct(engine.tok, "cuda")
    codes = {
        k: [t.tolist() for t in (ids, *pts, choices)]
        for k, (ids, pts, choices) in data.items()
    }
    if digest(codes) != CODES:
        raise ValueError("Different token sequences")
    return data


def ranked(inputs, weight):
    import torch

    if inputs.ndim != 2 or inputs.shape[1] != weight.shape[1]:
        raise ValueError("Invalid activation dimensions")
    scores = inputs.float().square().sum(0) * weight.float().square().sum(0)
    if not torch.isfinite(scores).all() or scores.max() <= 0:
        raise ValueError("Invalid channel score")
    return torch.argsort(scores, descending=True, stable=True)


def select(inputs, weight, n, seed):
    import torch

    order = ranked(inputs, weight)
    if not 0 < n < inputs.shape[1]:
        raise ValueError("Invalid activation dimensions")
    random = torch.randperm(len(order), generator=torch.Generator().manual_seed(seed))
    return {
        name: idx[:n].sort().values.to(inputs.device)
        for name, idx in (("random", random), ("cut", order))
    }


def calibrate(engine, batch, cfg):
    indices = {"random": [], "cut": []}
    hooks = []

    def capture(module, args):
        chosen = select(
            args[0][batch[1]], module.weight, cfg["keep"], SEED + len(indices["cut"])
        )
        for key, selections in indices.items():
            selections.append(chosen[key])

    try:
        for layer in core.layers_of(engine):
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(capture))
        reference = p.run_layers(engine, batch)[0]
    finally:
        for h in hooks:
            h.remove()
    if len(reference) != cfg["layers"] or len(indices["cut"]) != len(reference):
        raise ValueError("Bad layer count")
    return reference, indices


def weights(layer):
    mods = (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
    if any(m.bias is not None for m in mods):
        raise ValueError("Unexpected projection bias")
    return tuple(m.weight.detach() for m in mods)


@contextmanager
def sliced(layers, indices, cfg):
    """Retain only dropped rows on the host so the 14B GPU footprint stays bounded."""
    import torch

    undo = []
    axes = (0, 0, 1)
    h, w = cfg["hidden"], cfg["width"]
    try:
        for layer, keep in zip(layers, indices, strict=True):
            mats = weights(layer)
            if [tuple(v.shape) for v in mats] != [(w, h), (w, h), (h, w)]:
                raise ValueError("Wrong FFN shape")
            if (
                keep.shape != (cfg["keep"],)
                or not (keep[1:] > keep[:-1]).all()
                or keep.min() < 0
                or keep.max() >= w
            ):
                raise ValueError("Incorrect channel order")
            mask = torch.ones(w, dtype=torch.bool, device=keep.device)
            mask[keep] = False
            drop = mask.nonzero().flatten()
            extra = [
                v.index_select(dim, drop).cpu()
                for v, dim in zip(mats, axes, strict=True)
            ]
            core.assign(
                layer,
                [v.index_select(dim, keep) for v, dim in zip(mats, axes, strict=True)],
            )
            undo.append((layer, keep, drop, extra))
            del mats
        yield
    finally:
        for layer, keep, drop, extra in undo:
            restored = []
            for v, missing, dim in zip(weights(layer), extra, axes, strict=True):
                shape = list(v.shape)
                shape[dim] = w
                full = v.new_empty(shape)
                full.index_copy_(dim, keep, v)
                full.index_copy_(dim, drop, missing.to(v.device))
                restored.append(full)
            core.assign(layer, restored)


def probe(engine, data):
    return {
        name: p.run_layers(engine, data[name])[:2] for name in ("checked", "direct")
    }


def same(a, b):
    import torch

    for k in a:
        if not all(
            torch.equal(x, y)
            for x, y in zip((*a[k][0], a[k][1]), (*b[k][0], b[k][1]), strict=True)
        ):
            raise ValueError("Sampled state or decision changed on replay")


def count(engine):
    return sum(
        t.numel()
        for m in (core.backbone_of(engine), engine.model.lm_head)
        for t in m.parameters()
    )


def experiment(role, engine, cfg, data):
    import torch

    original = count(engine)
    reference, indices = calibrate(engine, data["fit"], cfg)
    target = probe(engine, data)
    records, adapters, files = {}, {}, {}
    layers = core.layers_of(engine)
    print(role, "Calibration finished", original, flush=True)
    with sliced(layers, indices["random"], cfg):
        random = probe(engine, data)
        narrowed = count(engine)
    same(target, probe(engine, data))
    with sliced(layers, indices["cut"], cfg):
        if count(engine) != narrowed:
            raise ValueError("Unequal parameter budgets")
        base = probe(engine, data)
        for name, values in (("intact", target), ("random", random), ("cut", base)):
            records[name] = p.compare(values, target, base)
            print(role, name, records[name], flush=True)
        del random
        for arm in geom.NAMES:
            states, scores, factors = p.run_layers(
                engine, data["fit"], reference=reference, arm=arm
            )
            dst = path(role, arm)
            torch.save([(a.cpu(), b.cpu()) for a, b in factors], dst)
            fitted = torch.load(dst, weights_only=True, map_location="cpu")
            files[arm] = {
                "sha": checksum(dst),
                "parameters": sum(a.numel() + b.numel() for a, b in fitted),
            }
            adapters[arm] = fitted
            with p.d.install(
                engine,
                [(a.to(states[0].device), b.to(states[0].device)) for a, b in fitted],
            ):
                replay = p.run_layers(engine, data["fit"])[:2]
                same({"fit": (states, scores)}, {"fit": replay})
                records[arm] = p.compare(probe(engine, data), target, base)
            same(base, probe(engine, data))
            print(role, arm, records[arm], flush=True)
    same(target, probe(engine, data))
    if count(engine) != original:
        raise ValueError("Failed to restore original width")
    return {
        "original": original,
        "narrowed": narrowed,
        "scores": records,
        "files": files,
        "geometry": geom.measure(adapters),
    }


def validate(role, cfg, result):
    depth, h, width = cfg["layers"], cfg["hidden"], cfg["keep"]
    if (
        result["original"] - result["narrowed"]
        != 3 * depth * h * (cfg["width"] - width)
        or result["narrowed"] <= 0
    ):
        raise ValueError("Wrong reduction")
    files = result["files"]
    if set(files) != set(geom.NAMES) or len({f["sha"] for f in files.values()}) != 3:
        raise ValueError("Wrong set of edits")
    for arm, meta in files.items():
        if meta["parameters"] != cfg["rank"] * depth * (h + width) or meta[
            "sha"
        ] != checksum(path(role, arm)):
            raise ValueError("Inconsistent adapter")
    scores = result["scores"]
    if set(scores) != set(NAMES):
        raise ValueError("Missing condition")
    for name, test in scores.items():
        if set(test) != {"checked", "direct"}:
            raise ValueError("Missing measurements")
        for key, n in (("checked", 32), ("direct", 64)):
            m, c, margin, ok, both = test[key]
            if (
                not all(map(math.isfinite, (m, c, margin)))
                or min(m, c) < 0
                or not 0 <= both <= n
                or not 2 * both <= ok <= n + both
            ):
                raise ValueError("Invalid result")
            if (name == "intact" and (m, c) != (0, 0)) or (
                name == "cut" and (m, c) != (1, 1)
            ):
                raise ValueError("Incorrect denominator")
    if len(result["geometry"]) != depth:
        raise ValueError("Missing layer")
    for g in result["geometry"]:
        if len(g) != 3 or any(len(r) != 3 for r in g):
            raise ValueError("Invalid geometry")
        for i in range(3):
            for j in range(3):
                v = g[i][j]
                if (
                    not math.isfinite(v)
                    or g[i][i] <= 0
                    or not math.isclose(v, g[j][i], abs_tol=1e-10)
                    or v * v > g[i][i] * g[j][j] * (1 + 1e-8)
                ):
                    raise ValueError("Invalid product")


def checked(role):
    doc = read(marker(role))
    result = doc["data"]
    if doc["config"] != config(role) or doc["digest"] != digest(result):
        raise ValueError("Different checkpoint or results")
    validate(role, doc["config"], result)
    return result


def run(role):
    import torch

    cfg = config(role)
    marker(role).parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    engine = Student(role=role, direct=True)
    with torch.no_grad():
        result = experiment(role, engine, cfg, batches(engine))
    validate(role, cfg, result)
    write(marker(role), {"config": cfg, "data": result, "digest": digest(result)})
    checked(role)


def jobs():
    from campaign import Work

    for role in SIZES:
        yield Work(
            "stream-transfer-" + role,
            marker(role),
            ("./torch-run", "stream_transfer.py", role),
        )


def report():
    directions, panel = [], []
    for role, label in LABELS.items():
        if not marker(role).is_file():
            continue
        res = checked(role)
        scores = res["scores"]
        g = res["geometry"]
        x, y = geom.summarize(g)[3:5]
        a, b = (scores[k]["checked"][1] for k in ("common", "change"))
        directions.append(
            row(
                label,
                f"{res['original']:,}",
                f"{res['narrowed']:,}",
                f"{res['files']['both']['parameters']:,}",
                f"{x:.4f}",
                f"{y:.4f}",
                f"{geom.stability(g)[0]}/{len(g)}",
                f"{a:.4f}",
                f"{b:.4f}",
                "Yes" if x > y and a < b else "No",
            )
        )
        for k, name in NAMES.items():
            w, d = scores[k]["checked"], scores[k]["direct"]
            panel.append(
                row(
                    label,
                    name,
                    f"{w[1]:.4f}",
                    w[4],
                    f"{d[0]:.4f}",
                    f"{d[1]:.4f}",
                    d[3],
                    d[4],
                )
            )
    if not directions:
        return []
    return [
        "### Does the pair-average fit transfer to distinct checkpoints?",
        "",
        "Each BF16 model supplies its own reference. We [fixed two predictions](ACTIVATIONS.md#does-fitting-the-pair-average-work-on-separately-trained-checkpoints) before running the tests. The full correction should be closer to the pair-average correction than to the change-only correction. Fitting the average should also leave less error in the response to a changed premise on the 32 held-out pairs. Layers counts individual layers where the first prediction held. The pooled cosines use all layers together. Both requires the pooled prediction and the error prediction.",
        "",
        "| Model | Text parameters | After cut | Added by fit | Mean cosine | Change cosine | Layers | Mean fit error | Change fit error | Both |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *directions,
        "",
        "We physically removed a quarter of feed-forward channels per layer in memory. The selected cut kept the channels with the highest activation energy times squared output column norm. All three fits start from this cut. Errors are relative to the selected cut, so smaller is better. Work error measures changes at the open work position. Checked supplies calculations. Direct uses 64 other pairs. Both token checks supply any shared initial answer tokens and score the first distinguishing token against the entire vocabulary. The closed-form corrections were saved and reloaded. These checks measure a mechanism within one architecture family. They do not measure exported size or autonomous reasoning.",
        "",
        "| Model | Condition | Work change error | Checked /32 | Direct mean error | Direct change error | Tokens /128 | Pairs /64 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *panel,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=SIZES)
    run(parser.parse_args().role)
