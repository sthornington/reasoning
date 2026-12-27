"""Distill only final action choices into mapped attention output columns."""

import argparse
import math
import random

from condition_map import measure, meta, prepare
from condition_study import (
    ARMS,
    GAINS,
    MODES,
    ROOT,
    SIZE,
    SMALL,
    check,
    edited,
    file,
    panel,
    source,
)
from condition_transfer import GRAFTS, transfer_spec, transplant
from core_fit import layers_of
from dispatch_fit import adapter
from dispatch_probe import by_layer, response
from distill_answers import store
from evidence_policy import ACTIONS
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import SEEDS, read

SETTINGS = {"epochs": 2, "rank": 8, "lr": 0.0006, "preserve": 0.5}


def first(r):
    words = r["text"].split()
    if r["done"] and words and words[0] in ACTIONS:
        return ACTIONS.index(words[0])
    return -1


def targets(direct, deliberating):
    # Identical prompt intersection, including each teacher's mistakes. No
    # filtering on correctness or fallbacks to an externally supplied answer.
    examples = panel("fit")
    out = {k: [] for k in ARMS if k not in GAINS and k not in GRAFTS}
    for q, d, t in zip(examples, direct, deliberating, strict=True):
        if q.uid != d["uid"] or q.uid != t["uid"]:
            raise ValueError("Reordered teacher actions")
        a, b = first(d), first(t)
        for k, v in (
            ("mentor", b),
            ("random", b),
            ("direct", a),
            ("oracle", ACTIONS.index(q.gold[0])),
        ):
            out[k].append(v if min(a, b) >= 0 else -1)
    if sum(v >= 0 for v in out["mentor"]) < len(examples) // 2:
        raise ValueError("Too few aligned teacher actions")
    return out


def supervision():
    return targets(
        *(
            check(read(file("teacher", "fit", m)), "fit", m, path_for("teacher").name)[
                "rows"
            ]
            for m in MODES
        )
    )


def recipe(seed, arm):
    scan = read(ROOT / str(seed) / "scan.json")
    if scan["meta"] != meta(seed) or arm not in ARMS:
        raise ValueError("Inconsistent site selection")
    if arm in GRAFTS:
        return {
            "source": scan["meta"]["model"],
            "scan": digest(scan),
            "seed": seed,
            "arm": arm,
            **transfer_spec(seed, arm, scan),
        }
    sites = scan["sites"][
        "random" if arm in ("random", "control", "smallcontrol") else "selected"
    ]
    by_layer(sites)
    return {
        "source": scan["meta"]["model"],
        "seed": seed,
        "arm": arm,
        "sites": sites,
        "scan": digest(scan),
        "targets": None if arm in GAINS else digest(supervision()[arm]),
        "settings": {"fraction": 0.25}
        if arm in SMALL
        else {}
        if arm in GAINS
        else SETTINGS,
    }


def loss(logits, labels, base):
    import torch.nn.functional as F

    if (
        logits.shape != base.shape
        or logits.shape != (len(labels), 4)
        or not (labels >= 0).any()
    ):
        raise ValueError("Invalid training batch")
    keep = labels >= 0
    z = logits[keep]
    # Encourage changing the decision to act, while preserving the student's
    # relative preference between the options and between the two lookup states.
    penalty = F.kl_div(
        F.log_softmax(z.reshape(-1, 2), dim=1),
        base[keep].reshape(-1, 2).softmax(dim=1),
        reduction="batchmean",
    )
    return F.cross_entropy(z, labels[keep]) + SETTINGS["preserve"] * penalty


def vocabulary_loss(logits, ids, labels, base):
    """Add minus log P(any legal action), keeping the four-way penalty identical."""
    import torch

    if logits.ndim != 2 or ids.shape != (4,) or ids.unique().numel() != 4:
        raise ValueError("Expected distinct single-token actions")
    legal = logits.index_select(1, ids)
    restricted = loss(legal, labels, base)
    keep = labels >= 0
    missing = torch.logsumexp(logits[keep].float(), dim=1) - torch.logsumexp(
        legal[keep].float(), dim=1
    )
    return restricted + missing.mean()


def objective_for(engine, batch, labels, reference, spec):
    if "normalization" not in spec:
        return loss(response(engine, batch), labels, reference)
    if spec["normalization"] != "vocabulary":
        raise ValueError("Unknown action normalization")
    from core_fit import backbone_of

    tokens, idx, pos, ids = batch
    h = backbone_of(engine)(input_ids=tokens, use_cache=False).last_hidden_state
    full = engine.model.lm_head(h[idx, pos]).float()
    return vocabulary_loss(full, ids, labels, reference)


def fit(engine, spec, modules, handles):
    import torch

    seed = spec["seed"]
    labels = torch.tensor(supervision()[spec["arm"]], device="cuda").reshape(-1, SIZE)
    data = prepare(engine.tok, "fit")
    with torch.no_grad():
        references = [response(engine, b) for b in data]
    torch.manual_seed(seed)
    params, merges = [], []
    groups = by_layer(spec["sites"])
    for i, m in sorted(modules.items()):
        pair, merge, h = adapter(m, groups[i], SETTINGS["rank"])
        params.extend(pair)
        handles.append(h)
        merges.append(merge)
    opt = torch.optim.AdamW(params, betas=(0.9, 0.98), weight_decay=0.0, fused=True)
    rng = random.Random(seed)
    order = [j for j, row in enumerate(labels) if (row >= 0).any()]
    steps = SETTINGS["epochs"] * len(order)
    step = 0
    for _ in range(SETTINGS["epochs"]):
        rng.shuffle(order)
        for j in order:
            step += 1
            opt.param_groups[0]["lr"] = (
                SETTINGS["lr"]
                * min(step / 4, 1)
                * (0.55 + 0.45 * math.cos(math.pi * step / steps))
            )
            opt.zero_grad(set_to_none=True)
            objective = objective_for(engine, data[j], labels[j], references[j], spec)
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            if step in (1, steps) or step % 8 == 0:
                print(
                    step,
                    steps,
                    "loss",
                    objective.item(),
                    "norm",
                    norm.item(),
                    flush=True,
                )
    if fingerprint(engine.model) != spec["source"]:
        raise RuntimeError("Source drift before merge")
    for merge in merges:
        merge()
    return sum(x.numel() for x in params)


def run(seed, arm):
    import torch

    spec = recipe(seed, arm)
    engine, fp = load_checked(source(seed))
    if fp != spec["source"]:
        raise ValueError("Wrong source")
    engine.model.requires_grad_(False)
    touched = set(by_layer(spec["sites"]))
    if spec.get("gain"):
        touched.update(by_layer(spec["gain"]))
    modules = {i: layers_of(engine)[i].self_attn.o_proj for i in sorted(touched)}
    originals = {i: m.weight for i, m in modules.items()}
    name = edited(seed, arm)
    tmp = LAB / (name + ".partial")
    tmp.mkdir(exist_ok=True)
    handles = []
    try:
        if arm in GRAFTS:
            transplant(engine, modules, spec)
            count = 0
        elif arm in GAINS:
            from argument_edit import scale_weight
            from dispatch_probe import changes

            factors = changes(spec["sites"], "cuda")
            if arm in SMALL:
                factors = 1 + (factors - 1) * spec["settings"]["fraction"]
            with torch.no_grad():
                for i, module in modules.items():
                    module.weight = scale_weight(originals[i], factors[i, 0])
            count = 0
        else:
            count = fit(engine, spec, modules, handles)
        with torch.no_grad():
            scores = measure(engine, prepare(engine.tok, "replicate"))
            store(engine, tmp)
        after = read(tmp / "export.json")
        before = read(LAB / source(seed) / "export.json")
        if (
            any(after[k] != before[k] for k in ("parameters", "bytes"))
            or after["digest"] == fp
        ):
            raise RuntimeError("Changed capacity or ineffective edit")
        write(tmp / "width.json", read(LAB / source(seed) / "width.json"))
        write(
            tmp / "validation.json",
            {"model": after["digest"], "scores": scores.tolist(), "trainable": count},
        )
    finally:
        for h in handles:
            h.remove()
        for i, w in originals.items():
            modules[i].weight = w
        if fingerprint(engine.model) != fp:
            raise RuntimeError("Source restoration failed")
    write(tmp / "condition.json", spec)
    tmp.rename(LAB / name)


def verify(name, engine, identity):
    import torch

    _, seed, mode = name.split("_")
    if read(LAB / name / "condition.json") != recipe(
        int(seed), mode.removeprefix("match")
    ):
        raise ValueError("Wrong edit recipe")
    record = read(LAB / name / "validation.json")
    with torch.no_grad():
        result = measure(engine, prepare(engine.tok, "replicate"))
    if record["model"] != identity or record["scores"] != result.tolist():
        raise ValueError("Different contrast after reload")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("arm", choices=ARMS)
    opts = p.parse_args()
    run(opts.seed, opts.arm)
