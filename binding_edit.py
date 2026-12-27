"""Fold calibrated head gains into dense weights or remove complete attention groups."""

import argparse
from contextlib import contextmanager

from binding import CUTS, FORMS, GAINS, MARGINS, PROTECTED, ROOT, export, source
from binding_probe import (
    DEPTH,
    FAN,
    HEADS,
    KV,
    SPAN,
    coefficients,
    identities,
    measure,
    prepare,
)
from core_calibration import packed
from core_fit import backbone_of, layers_of, ntext, recover
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import DAMPING, SEEDS, read

REFIT = ("repair", "energy", "sample")
PACKED = 64


def stats(seed):
    return LAB / f"binding-{seed}-moments.pt"


def calibrate(seed):
    import torch

    base, identity = load_checked(source(seed))
    modules = [layer.self_attn.o_proj for layer in layers_of(base)]
    width = HEADS * SPAN
    grams = [torch.zeros((width, width), device="cuda") for _ in modules]
    blocks = packed(base.tok, "fit", PACKED)
    discovery = prepare(base.tok, "map")
    total = 0
    with torch.no_grad():

        def collect(i):
            def accumulate(module, inputs):
                x = inputs[0].reshape(-1, width)
                grams[i].add_(torch.mm(x.T, x, out_dtype=torch.float32))

            return accumulate

        handles = [
            m.register_forward_pre_hook(collect(i)) for i, m in enumerate(modules)
        ]
        try:
            for batch in blocks.split(8):
                backbone_of(base)(input_ids=batch.to("cuda"), use_cache=False)
                total += batch.numel()
            for tokens, _, positions, _ in discovery:
                if not (positions[1::2] == tokens.size(1) - 1).all():
                    raise RuntimeError("Unexpected padding")
                backbone_of(base)(input_ids=tokens, use_cache=False)
                total += tokens.numel()
        finally:
            for handle in handles:
                handle.remove()
        energy = []
        for module, gram in zip(modules, grams, strict=True):
            if not torch.isfinite(gram).all():
                raise RuntimeError("Bad covariance")
            score = (
                (gram.diagonal() * module.weight.float().square().sum(0))
                .view(KV, -1)
                .sum(1)
            )
            energy.append(score.argsort(stable=True)[:2].tolist())
        if fingerprint(base.model) != identity:
            raise RuntimeError("Calibration altered source")
        meta = {
            **identities(seed),
            "tokens": total,
            "packed": PACKED,
            "energy": energy,
            "damping": DAMPING,
        }
        path = stats(seed)
        tmp = path.with_suffix(".partial")
        torch.save({"meta": meta, "grams": [gram.cpu() for gram in grams]}, tmp)
        tmp.replace(path)
        write(ROOT / str(seed) / "calibration.json", meta)


def plan(seed, arm):
    record = read(ROOT / str(seed) / "scan.json")
    meta = identities(seed)
    if any(record[k] != v for k, v in meta.items()):
        raise RuntimeError("Stale activation scan")
    selected = record["selected"]
    spec = {"arm": arm, "seed": seed, "source": meta["source"], "scan": digest(record)}
    if arm in MARGINS + FORMS:
        from binding_margin import identity

        varied = arm in FORMS
        data = read(ROOT / str(seed) / ("forms.json" if varied else "margins.json"))
        if (
            data["meta"] != identity(seed, varied)
            or data["meta"]["source"] != spec["source"]
        ):
            raise RuntimeError("Stale operation gradients")
        return {**spec, "sites": data["arms"][arm]["scales"], "margins": digest(data)}
    if arm in PROTECTED:
        from binding_protect import RIDGE
        from subtraction import tasks

        guard = read(ROOT / str(seed) / "protection.json")
        if (
            guard["source"] != meta["source"]
            or guard["scan"] != spec["scan"]
            or guard["inventory"] != digest(tasks("fit"))
            or guard["damping"] != RIDGE
        ):
            raise RuntimeError("Stale arithmetic protection")
        return {
            **spec,
            "sites": guard["arms"][arm]["scales"],
            "protection": digest(guard),
        }
    if arm in REFIT:
        fit = read(ROOT / str(seed) / "calibration.json")
        if (
            any(fit[k] != v for k, v in meta.items())
            or fit["packed"] != PACKED
            or fit["damping"] != DAMPING
        ):
            raise RuntimeError("Stale moments")
        selected = {**selected, "energy": fit["energy"]}
        spec["calibration"] = digest(fit)
    key = "trim" if arm == "repair" else arm
    return {**spec, "sites": selected[key]}


def indices(pair, device, *, kv=KV, span=SPAN, fan=FAN):
    import torch

    if len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= set(range(kv)):
        raise ValueError("Invalid pruning set")
    groups = torch.tensor([k for k in range(kv) if k not in pair], device=device)

    def expand(width):
        return (groups[:, None] * width + torch.arange(width, device=device)).reshape(
            -1
        )

    return expand(span * fan), expand(span)


@contextmanager
def edited(engine, spec, grams=None):
    import torch
    from torch import nn

    config = engine.model.config
    configs = [config]
    if backbone_of(engine).config is not config:
        configs.append(backbone_of(engine).config)
    if (config.num_attention_heads, config.num_key_value_heads, config.head_dim) != (
        HEADS,
        KV,
        SPAN,
    ) or len(layers_of(engine)) != DEPTH:
        raise ValueError("Wrong architecture")
    old = []
    arm = spec["arm"]
    if arm not in GAINS + CUTS or (grams is not None) != (arm in REFIT):
        raise ValueError("Wrong correction")
    if arm in CUTS and len(spec["sites"]) != DEPTH:
        raise ValueError("Wrong pruning depth")

    def set_weight(module, weight):
        if not torch.isfinite(weight).all():
            raise ValueError("Bad projection")
        old.append((module, module.weight))
        module.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        module.out_features, module.in_features = weight.shape

    try:
        if arm in GAINS:
            values = (
                torch.tensor(spec["sites"], dtype=torch.float32)
                if arm in PROTECTED + MARGINS + FORMS
                else coefficients({arm: spec["sites"]}, arm, "cpu")[:, 0]
            )
            if (
                values.shape != (DEPTH, HEADS)
                or not torch.isfinite(values).all()
                or (values <= 0).any()
            ):
                raise ValueError("Invalid head gains")
            for i, layer in enumerate(layers_of(engine)):
                if (values[i] != 1).any():
                    module = layer.self_attn.o_proj
                    factor = values[i].repeat_interleave(SPAN).to(module.weight.device)
                    set_weight(
                        module, (module.weight.float() * factor).to(module.weight.dtype)
                    )
        else:
            for i, layer in enumerate(layers_of(engine)):
                attn = layer.self_attn
                w = attn.o_proj.weight
                q, kv = indices(spec["sites"][i], w.device)
                for module, keep in (
                    (attn.q_proj, q),
                    (attn.k_proj, kv),
                    (attn.v_proj, kv),
                ):
                    set_weight(module, module.weight.index_select(0, keep))
                out = (
                    w.index_select(1, q)
                    if grams is None
                    else recover(w, grams[i].to(w.device), q, DAMPING)
                )
                set_weight(attn.o_proj, out)
            for c in configs:
                c.num_attention_heads = HEADS - 2 * FAN
                c.num_key_value_heads = KV - 2
        yield
    finally:
        for module, w in old:
            module.weight = w
            module.out_features, module.in_features = w.shape
        for c in configs:
            c.num_attention_heads = HEADS
            c.num_key_value_heads = KV


def validate_shape(engine, arm, before):
    q, k = (HEADS - 2 * FAN, KV - 2) if arm in CUTS else (HEADS, KV)
    w = engine.model.config.hidden_size
    for layer in layers_of(engine):
        a = layer.self_attn
        dims = [tuple(m.weight.shape) for m in (a.q_proj, a.k_proj, a.v_proj, a.o_proj)]
        if (
            dims != [(q * SPAN, w), (k * SPAN, w), (k * SPAN, w), (w, q * SPAN)]
            or a.num_key_value_groups != FAN
        ):
            raise ValueError("Incorrect physical head layout")
    expected = before - 2 * w * SPAN * ((HEADS - q) + (KV - k)) * DEPTH
    if ntext(engine) != expected:
        raise ValueError("Unexpected parameter budget")


def run(seed, arm):
    import torch

    engine, identity = load_checked(source(seed))
    spec = plan(seed, arm)
    if spec["source"] != identity:
        raise RuntimeError("Wrong source")
    grams = None
    if arm in REFIT:
        data = torch.load(stats(seed), map_location="cpu", weights_only=True, mmap=True)
        if digest(data["meta"]) != spec["calibration"]:
            raise ValueError("Moments changed")
        grams = data["grams"]
    before = ntext(engine)
    target = LAB / export(seed, arm)
    tmp = target.with_name(target.name + ".partial")
    tmp.mkdir(exist_ok=True)
    validation = prepare(engine.tok, "replicate")
    with torch.no_grad():
        try:
            with edited(engine, spec, grams):
                validate_shape(engine, arm, before)
                replicated = measure(engine, validation)
                store(engine, tmp)
                saved = read(tmp / "export.json")
                if saved["digest"] == identity:
                    raise RuntimeError("Empty edit")
                write(
                    tmp / "replicate.json",
                    {"digest": saved["digest"], "scores": replicated.tolist()},
                )
                if arm in MARGINS + FORMS:
                    from binding_margin import replicate

                    write(tmp / "contrast.json", replicate(engine, saved["digest"]))
                write(tmp / "binding.json", spec)
        finally:
            validate_shape(engine, "source", before)
            if fingerprint(engine.model) != identity:
                raise RuntimeError("Failed weight rollback")
    tmp.rename(target)


def verify(name, engine, identity):
    import torch

    _, s, arm = name.split("_")
    seed = int(s)
    if read(LAB / name / "binding.json") != plan(seed, arm):
        raise RuntimeError("Incorrect edit recipe")
    validate_shape(engine, arm, read(LAB / source(seed) / "export.json")["parameters"])
    with torch.no_grad():
        values = measure(engine, prepare(engine.tok, "replicate"))
        if arm in MARGINS + FORMS:
            from binding_margin import replicate

            if read(LAB / name / "contrast.json") != replicate(engine, identity):
                raise RuntimeError("Different reloaded digit contrasts")
    if read(LAB / name / "replicate.json") != {
        "digest": identity,
        "scores": values.tolist(),
    }:
        raise RuntimeError("Reload changed the replication outcomes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("arm", choices=GAINS + CUTS + ("calibrate",))
    args = p.parse_args()
    if args.arm == "calibrate":
        calibrate(args.seed)
    else:
        run(args.seed, args.arm)
