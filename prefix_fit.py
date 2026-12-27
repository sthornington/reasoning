"""Recover a smaller model's conditional next-token distribution after narrowing."""

import hashlib
import math
import random

import prefix_effect as study
from core_fit import layers_of
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import low_rank
from width_study import read

ARMS = {
    "paired": ("selected", 4.0),
    "ordinary": ("selected", 0.0),
    "weak": ("weak", 4.0),
    "random": ("random", 4.0),
}
SETTINGS = {"rank": 32, "rate": 0.00035, "gain": 2, "epochs": 3, "seed": 234057}
DONE = study.ROOT / "fit.json"


def name(arm):
    if arm not in ARMS:
        raise ValueError("Unknown prefix edit")
    return "prefix_3072_" + arm


def folder(arm):
    return LAB / name(arm)


def config(arm):
    result = study.validate(read(study.DONE))
    sites, weight = ARMS[arm]
    return {
        "version": 1,
        "arm": arm,
        "settings": SETTINGS,
        "study": result["spec"],
        "map": result["digest"],
        "locations": sorted(result["sites"][sites]),
        "coefficient": weight,
    }


def objective(predicted, target, valid, coefficient):
    """KL on both sequences plus conditional KL of the premise given a token."""
    import torch

    if (
        predicted.shape != target.shape
        or predicted.ndim != 5
        or predicted.shape[2] != 2
        or valid.shape != target.shape[:2] + target.shape[3:4]
        or not valid.any(-1).all()
    ):
        raise ValueError("Unmatched distillation targets")
    logp = target.float().log_softmax(dim=-1)
    logq = predicted.float().log_softmax(dim=-1)
    p = logp.exp()
    difference = logp - logq
    kl = (p * difference).sum(-1).mean(2)
    if coefficient:
        # Both premises have prior probability one half. The prior cancels.
        normalization = torch.logsumexp(logp, dim=2, keepdim=True) - torch.logsumexp(
            logq, dim=2, keepdim=True
        )
        posterior = (p * (difference - normalization)).sum(-1).mean(2)
        kl = kl + coefficient * posterior
    return ((kl * valid).sum(-1) / valid.sum(-1)).mean()


def signatures(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def targets(parent, split):
    import torch

    data = []
    with torch.no_grad():
        for batch, _ in study.batches(parent, split):
            target = study.logits(parent, batch)
            masks = study.focus(target.softmax(-1), batch[1])
            data.append((batch, target.bfloat16(), masks))
    if len(data) * study.BATCH * 2 != len(study.questions(split)):
        raise ValueError("Missing teaching batches")
    return data


def observations(engine, data):
    scores = []
    checks = []
    for batch, target, masks in data:
        logits = study.logits(engine, batch)
        checks.append(signatures(logits))
        scores.extend(
            study.scores(logits.softmax(-1), target.float().softmax(-1), masks)
        )
    return {"digest": digest(checks), "scores": scores}


def learn(modules, engine, train, coefficient):
    import torch

    s = SETTINGS
    torch.manual_seed(s["seed"])
    order = list(range(len(train)))
    rng = random.Random(s["seed"])
    hooks = []
    history = []
    try:
        factors = [
            low_rank(m, s["rank"], gain=s["gain"], handles=hooks)[0] for m in modules
        ]
        weights = [v for pair in factors for v in pair]
        opt = torch.optim.AdamW(
            weights,
            lr=s["rate"],
            betas=(0.9, 0.98),
            weight_decay=0.0,
            fused=weights[0].is_cuda,
        )
        for epoch in range(s["epochs"]):
            rng.shuffle(order)
            for i in order:
                batch, target, (_, valid) = train[i]
                opt.zero_grad(set_to_none=True)
                predicted = study.logits(engine, batch)
                loss = objective(predicted, target, valid, coefficient)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(weights, 1.0, error_if_nonfinite=True)
                opt.step()
                history.append(loss.item())
            print("Epoch", epoch + 1, history[-1], flush=True)
        with torch.no_grad():
            new = [
                (m.weight.float() + s["gain"] * (b @ a)).to(m.weight.dtype)
                for m, (a, b) in zip(modules, factors, strict=True)
            ]
    finally:
        for h in hooks:
            h.remove()
    if any(
        not torch.all(torch.isfinite(w)) or torch.equal(w, m.weight)
        for m, w in zip(modules, new, strict=True)
    ):
        raise ValueError("Invalid fitted weights")
    return new, history


def apply_and_save(modules, new, engine, tests, save):
    import torch
    import torch.nn.functional as F

    original = [m.weight for m in modules]
    hooks = []

    def substitute(w):
        def update(module, args, output):
            return F.linear(args[0], w)

        return update

    with torch.no_grad():
        before = observations(engine, tests)
        try:
            for m, w in zip(modules, new, strict=True):
                if m.bias is not None or w.shape != m.weight.shape:
                    raise ValueError("Invalid site")
                hooks.append(m.register_forward_hook(substitute(w)))
            expected = observations(engine, tests)
        finally:
            for h in hooks:
                h.remove()
        try:
            for m, w in zip(modules, new, strict=True):
                m.weight = torch.nn.Parameter(w, requires_grad=False)
            actual = observations(engine, tests)
            if actual != expected or actual["digest"] == before["digest"]:
                raise ValueError("Failed to reproduce or change next-token choices")
            save(before, actual)
        finally:
            for m, w in zip(modules, original, strict=True):
                m.weight = w
        if observations(engine, tests) != before:
            raise ValueError("Prediction rollback failed")


def checked(arm):
    base = folder(arm)
    cfg = config(arm)
    info = read(base / "export.json")
    source = read(LAB / study.drift.SOURCE / "export.json")
    meta = read(base / "study.json")
    if (
        meta["config"] != cfg
        or info["digest"] == source["digest"]
        or source["digest"] != cfg["study"]["source"]
        or any(info[k] != source[k] for k in ("parameters", "bytes"))
        or len(meta["loss"])
        != len(study.questions("fit")) // (2 * study.BATCH) * SETTINGS["epochs"]
        or not all(math.isfinite(x) and x >= -1e-5 for x in meta["loss"])
    ):
        raise ValueError("Wrong compressed checkpoint")
    for key in ("before", "after"):
        rows = meta[key]["scores"]
        if len(rows) * 2 != len(study.questions("test")) or any(
            len(r) != 4 or not all(0 <= x <= 1.0001 for x in r) for r in rows
        ):
            raise ValueError("Invalid test")
    if meta["before"]["digest"] == meta["after"]["digest"]:
        raise ValueError("Missing weight effect")
    return {"model": info["digest"], "meta": digest(meta)}


def verified(arm):
    marker = read(DONE)
    info = checked(arm)
    if set(marker) != set(ARMS) or marker[arm] != info:
        raise ValueError("Unverified compressed edit")
    return info["model"]


def run():
    import torch

    small, parent = study.load()
    small.model.requires_grad_(False)
    train = targets(parent, "fit")
    tests = targets(parent, "test")
    identities = digest(
        [
            (signatures(batch[0]), signatures(target.float()))
            for batch, target, _ in train + tests
        ]
    )
    if fingerprint(parent.model) != study.spec()["reference"]:
        raise ValueError("Changed reference")
    del parent
    results = {}
    for arm in ARMS:
        cfg = config(arm)
        dest = folder(arm)
        print("Training", arm, cfg["locations"], flush=True)
        if not dest.exists():
            temporary = dest.with_suffix(".partial")
            temporary.mkdir(exist_ok=True)
            modules = [layers_of(small)[i].mlp.down_proj for i in cfg["locations"]]
            edits, losses = learn(modules, small, train, cfg["coefficient"])

            def save(before, after, temporary=temporary, cfg=cfg, losses=losses):
                store(small, temporary)
                write(
                    temporary / "study.json",
                    {
                        "config": cfg,
                        "targets": identities,
                        "loss": losses,
                        "before": before,
                        "after": after,
                    },
                )

            apply_and_save(modules, edits, small, tests, save)
            if fingerprint(small.model) != cfg["study"]["source"]:
                raise ValueError("Failed rollback")
            temporary.rename(dest)
        meta = read(dest / "study.json")
        results[arm] = checked(arm)
        reloaded, identity = load_checked(name(arm))
        with torch.inference_mode():
            if (
                identity != results[arm]["model"]
                or meta["targets"] != identities
                or meta["before"] != observations(small, tests)
                or meta["after"] != observations(reloaded, tests)
            ):
                raise ValueError("Independent reload failed")
        print("Verified", arm, flush=True)
        del reloaded
    write(DONE, results)


def job():
    from campaign import Work

    return Work("prefix-fit", DONE, ("./torch-run", "prefix_fit.py"), (study.DONE,))


if __name__ == "__main__":
    run()
