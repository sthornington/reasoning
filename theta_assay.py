"""A local latent-steering experiment on real weight windows from Ministral 8B."""

import argparse
import json
import sys
from pathlib import Path

from core_calibration import ROOT, packed
from core_fit import layers_of, loss
from follow_records import BOOKS, CAPITALS, answer_prefixes, examples
from get_theta import SIZES
from infer import Student
from layer_probe import divergence, summary
from localize import FACTS
from localize import examples as country_split


def capital_set(train):
    names = {r[1] for r in country_split(train)}
    return "\n".join(
        s.replace(" ", "|", 1)
        for s in FACTS.splitlines()
        if s.split(" ", 1)[0] in names
    )


def records(training):
    rows = list(examples(capital_set(training), "capital", "Atlas", "capital"))
    if not training:
        rows.extend(examples(BOOKS, "author", "Catalog", "author"))
    return rows


def measurement(engine, items):
    import torch

    prepared = [divergence(engine.tok, *row[2:]) for row in items]
    ids, keys, other, shared = zip(*prepared, strict=True)
    batch = engine.tok.pad(
        {"input_ids": list(ids)}, padding=True, return_tensors="pt"
    ).to("cuda")
    pos = (batch.attention_mask.cumsum(-1) - 1).clamp_min(0)
    right = torch.tensor(keys, device="cuda")
    wrong = torch.tensor(other, device="cuda")
    rows = torch.arange(len(items), device="cuda")
    backbone = engine.model.model.language_model

    def forward():
        hidden = backbone(**batch, position_ids=pos, use_cache=False).last_hidden_state[
            :, -1
        ]
        return engine.model.lm_head(hidden).float()

    def objective():
        logits = forward()
        return torch.nn.functional.cross_entropy(logits, right)

    @torch.no_grad()
    def assess():
        logits = forward()
        delta = (logits[rows, right] - logits[rows, wrong]).tolist()
        passed = (logits.argmax(-1) == right).tolist()
        output = [
            {"task": item[0], "uid": item[1], "margin": d, "top": hit, "shared": s}
            for item, d, hit, s in zip(items, delta, passed, shared, strict=True)
        ]
        return {
            "summary": summary(output),
            "rows": output,
            "ce": torch.nn.functional.cross_entropy(logits, right).item(),
        }

    return objective, assess


def projection_direction(pipe, original, key, rows, gradient):
    import torch

    # Resolve the actual full tensor descriptor first, then process complete rows
    # in contiguous windows using their native positions.
    model = pipe.model
    windows = pipe.prepare_state({key: original.detach().cpu()})
    windows = [windows[i] for i in rows]
    for window, i in zip(windows, rows, strict=True):
        assert int(window.pos[0, 1]) == 128 * i and window.mask.all()
    positions = [w.pos for w in windows]
    signals = [w.signals for w in windows]
    z = torch.stack(
        model.encode(
            [w.tokens for w in windows], positions, signals=signals, batch_size=4
        )
    ).to("cuda")
    pos = torch.stack(positions).to("cuda")
    cond = {
        name: torch.stack([s[name] for s in signals]).to("cuda") for name in signals[0]
    }

    def decode(latent):
        return model.decode(
            latent, pos, signals=cond, output_device=None, batch_size=4
        ).reshape_as(gradient)

    z = z.detach().clone().requires_grad_()
    before = decode(z)
    grad_z = torch.autograd.grad(before, z, grad_outputs=gradient)[0]
    with torch.no_grad():
        step = 0.005 * z.norm() / grad_z.norm().clamp_min(1e-12)
        proposal = decode(z - step * grad_z) - before
        random = torch.randn_like(z)
        shuffled = decode(z + 0.005 * z.norm() / random.norm() * random) - before
    return before.detach(), proposal.detach(), shuffled.detach(), list(z.shape)


def main(layer, window_count, out, size="200M", engine=None):
    import torch

    sys.path.extend([".local/theta-src/src", ".local/theta-deps"])
    from theta import WeightSpacePipeline

    torch.manual_seed(6812)
    torch.set_num_threads(5)
    pipe = WeightSpacePipeline.from_pretrained(
        Path("/models") / f"theta-{size}" / SIZES[size], disable_mmap=True
    )
    pipe.model.eval().requires_grad_(False).to("cuda")
    print("Theta loaded", sum(t.numel() for t in pipe.model.parameters()), flush=True)
    if engine is None:
        engine = Student(role="middle", kernels=False, direct=True)
    engine.model.requires_grad_(False)
    weight = layers_of(engine)[layer].mlp.up_proj.weight
    key = f"language_model.model.layers.{layer}.mlp.up_proj.weight"
    assert weight.shape == (14336, 4096)
    objective, discovery = measurement(engine, records(True))
    _, held = measurement(engine, records(False))
    names = records(False) + list(examples(CAPITALS, "extra", "Atlas", "capital"))
    check_names = answer_prefixes(engine, names)
    blocks = packed(engine.tok, "dev", 8).to("cuda")
    weight.requires_grad_(True)
    grad = torch.autograd.grad(objective(), weight)[0].float()
    weight.requires_grad_(False)
    assert torch.isfinite(grad).all()
    # The same train-only choice and norm budget apply to all steering controls.
    indices = grad.reshape(112, -1).norm(dim=1).topk(window_count).indices.sort().values
    rows = (indices[:, None] * 128 + torch.arange(128, device="cuda")).flatten()
    initial = weight.index_select(0, rows).float()
    gradient = grad.index_select(0, rows)
    del grad
    reconstructed, step, random, shape = projection_direction(
        pipe, weight, key, indices.tolist(), gradient
    )
    stats = {
        "theta": size,
        "key": key,
        "windows": indices.tolist(),
        "latent_shape": shape,
        "relative_error": ((initial - reconstructed).norm() / initial.norm()).item(),
        "cosine": torch.nn.functional.cosine_similarity(
            initial.flatten(), reconstructed.flatten(), dim=0
        ).item(),
    }
    print(json.dumps(stats), flush=True)
    out.mkdir(exist_ok=True, parents=True)
    (out / "setup.json").write_text(json.dumps(stats))

    def scale(direction):
        assert direction.isfinite().all() and direction.norm() > 0
        return direction * (0.02 * initial.norm() / direction.norm())

    @torch.no_grad()
    def test(label, updated):
        weight.index_copy_(0, rows, updated.to(weight.dtype))
        delta = weight.index_select(0, rows).float() - initial
        a, b = discovery(), held()
        data = {
            "label": label,
            "norm": float(delta.norm() / initial.norm()),
            "predicted_ce_change": float((gradient * delta).sum()),
            "train_ce": a["ce"],
            "held_ce": b["ce"],
            "nll": sum(loss(engine, blocks)) / len(blocks),
        }
        print(json.dumps(data), [v["top"] for v in b["summary"].values()], flush=True)
        full = [
            {"task": row[0], "uid": row[1], "correct": success}
            for row, success in zip(names, check_names(None, 1), strict=True)
        ]
        passed = {(r["uid"], r["task"].split("/")[1]) for r in full if r["correct"]}
        both = sum((k, "ignore") in passed for k, v in passed if v == "changed")
        print("Full prefixes", len(passed), "of", len(full), "both", both, flush=True)
        obj = {"metrics": data, "discovery": a, "evaluation": b, "names": full}
        (out / f"{label}.json").write_text(json.dumps(obj, indent=2))
        return obj

    base = test("parent", initial)
    try:
        test("roundtrip", reconstructed)
        test("theta", initial + scale(step))
        test("reverse", initial - scale(step))
        test("random-latent", initial + scale(random))
        test("direct", initial + scale(-gradient))
    finally:
        with torch.no_grad():
            weight.index_copy_(0, rows, initial.to(weight.dtype))
    restored = test("restored", initial)
    assert (
        restored["names"] == base["names"]
        and restored["discovery"] == base["discovery"]
        and restored["evaluation"] == base["evaluation"]
        and restored["metrics"]["nll"] == base["metrics"]["nll"]
    )
    print("Restoration verified", flush=True)
    return engine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, default=12)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "theta")
    parser.add_argument("--sizes", nargs="+", default=["200M"], choices=SIZES)
    args = parser.parse_args()
    engine = None
    for size in args.sizes:
        dest = (
            args.out
            if size == "200M"
            else args.out.parent / (args.out.name + "-" + size)
        )
        engine = main(args.layer, args.windows, dest, size, engine)
