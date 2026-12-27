"""Fit a standalone smaller model to a larger one's response to a causal swap."""

import argparse
import math
import random

import interchange as task
import pair_labels
from core_fit import layers_of
from depth_fit import FINAL
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from relay_study import check, collect, path
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import low_rank
from width_study import SEEDS, read

ARMS = {
    "ordinary": "Ordinary scores",
    "paired": "Scores and swaps",
    "offset": "Mispaired swaps",
    "hard": "Top choice",
}
EXPLICIT = {
    "mass": "Ordinary plus options",
    "masspair": "Swaps plus options",
    "massshift": "Mispaired plus options",
}
CONTROLS = {"self": "Self plus options", "choices": "Options alone"}
ARMS.update(EXPLICIT)
ARMS.update(CONTROLS)
WITH_OPTIONS = set(EXPLICIT) | set(CONTROLS) | set(pair_labels.ARMS)
SEED = 473919
BATCH = 4
EPOCHS = 2
RANK = 8
RATE = 0.00024
TEMP = 2.0


def name(arm):
    if arm not in ARMS and arm not in pair_labels.ARMS:
        raise ValueError("Unknown treatment")
    return "interchange_" + arm


def candidates(seed):
    return (
        {name(k): "Decision fit · " + v for k, v in (ARMS | pair_labels.ARMS).items()}
        if seed == SEEDS[0]
        else {}
    )


def record(arm):
    return task.BASE / name(arm) / "complete.json"


def targets(teacher, arm):
    """Keep unperturbed scores identical. Move complete change vectors in the control."""
    name(arm)
    if arm in pair_labels.ARMS:
        scores = pair_labels.labels(arm, teacher)
        return scores, [[0.0] * 4 for _ in scores]
    baseline = teacher["fit"]["base"]
    patched = teacher["fit"][str(teacher["best"])]
    delta = [
        [p - b for p, b in zip(y, x, strict=True)]
        for x, y in zip(baseline, patched, strict=True)
    ]
    if arm in ("offset", "massshift"):
        n = task.N["fit"]
        delta = [delta[(i // n) * n + (i + 1) % n] for i in range(len(delta))]
    return baseline, delta


def donor(arm):
    if arm in pair_labels.ARMS:
        return task.checked(pair_labels.reference(arm))
    return task.checked("small" if arm in CONTROLS else "dense")


def plan(arm):
    teacher = donor(arm)
    student = task.checked("small")
    if teacher["tokens"] != student["tokens"]:
        raise ValueError("Different training inputs")
    return {
        "arm": arm,
        "donor": teacher["spec"]["source"],
        "student": student["spec"]["source"],
        "tokens": student["tokens"],
        "teacher_site": teacher["best"],
        "site": student["best"],
        "targets": digest(targets(teacher, arm)),
        "discovery": digest([teacher["map"], student["map"]]),
        "rank": RANK,
        "epochs": EPOCHS,
        "batch": BATCH,
        "rate": RATE,
        "seed": SEED,
        "temperature": TEMP,
        **({"option_mass": 1.0} if arm in WITH_OPTIONS else {}),
    }


def objective(arm, observed, prediction, baseline, delta):
    import torch
    import torch.nn.functional as F

    name(arm)
    if arm == "hard":
        return F.binary_cross_entropy_with_logits(observed, (baseline > 0).float())
    prob = torch.sigmoid(baseline / TEMP)
    primary = F.binary_cross_entropy_with_logits(observed / TEMP, prob) * TEMP**2
    if arm == "choices":
        return observed.sum() * 0
    if arm in ("ordinary", "mass", "self") or arm in pair_labels.ARMS:
        return primary
    # A unit of error is one nat on the donor's intervention-induced margin change.
    return primary + 0.5 * F.smooth_l1_loss(prediction - observed, delta)


def train(arm, info):
    import torch

    folder = LAB / name(arm)
    if folder.exists():
        if read(folder / "treatment.json")["plan"] != info:
            raise ValueError("Different saved treatment")
        return
    teacher = donor(arm)
    student, fp = load_checked(task.SOURCE)
    data = task.groups("fit")
    if (
        fp != info["student"]
        or digest(task.tokens(student.tok, data)) != info["tokens"]
    ):
        raise ValueError("Unexpected student or training tokens")
    ref, delta = [torch.tensor(x, device="cuda") for x in targets(teacher, arm)]
    student.model.requires_grad_(False)
    torch.manual_seed(SEED)
    site = info["site"]
    params, merges, modules = [], [], []
    for i in range(site - 2, site + 1):
        attn = layers_of(student)[i].self_attn
        for proj in (attn.q_proj, attn.v_proj):
            pair, merge = low_rank(proj, RANK)
            params.extend(pair)
            merges.append(merge)
            modules.append(proj)
    opt = torch.optim.AdamW(
        params, lr=RATE, betas=(0.9, 0.98), weight_decay=0.0, fused=True
    )
    rng = random.Random(SEED)
    history = []
    for epoch in range(EPOCHS):
        order = list(range(len(data)))
        rng.shuffle(order)
        for start in range(0, len(data), BATCH):
            idx = order[start : start + BATCH]
            inputs = task.batch(student.tok, [data[i] for i in idx])
            step = len(history) + 1
            warm = min(step / 4, 1)
            opt.param_groups[0]["lr"] = (
                RATE
                * warm
                * (
                    0.55
                    + 0.45 * math.cos(math.pi * step / (EPOCHS * len(data) / BATCH))
                )
            )
            opt.zero_grad(set_to_none=True)
            option_loss = 0.0
            if arm in WITH_OPTIONS:
                observed, option_loss = task.margins(student, inputs, choices=True)
            else:
                observed = task.margins(student, inputs)
            prediction = None
            if arm in ("paired", "offset", "masspair", "massshift"):
                with task.swap(layers_of(student)[site]):
                    prediction = task.margins(student, inputs)
            loss = (
                objective(arm, observed, prediction, ref[idx], delta[idx]) + option_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            history.append(loss.item())
            if step % 12 == 0:
                print(arm, step, "loss", history[-1], flush=True)
    originals = [proj.weight for proj in modules]
    norms = []
    try:
        for proj, old, merge in zip(modules, originals, merges, strict=True):
            merge()
            norms.append((proj.weight.float() - old.float()).norm().item())
        if not all(0 < x < math.inf for x in norms):
            raise ValueError("Empty or nonfinite edit")
        tmp = folder.with_suffix(".partial")
        tmp.mkdir(exist_ok=True)
        store(student, tmp)
        write(tmp / "width.json", read(LAB / task.SOURCE / "width.json"))
        with torch.no_grad():
            replay = task.margins(
                student, task.batch(student.tok, task.groups("map")[:6])
            ).tolist()
        write(
            tmp / "treatment.json",
            {"plan": info, "reload": replay, "loss": history, "norms": norms},
        )
    finally:
        for proj, old in zip(modules, originals, strict=True):
            proj.weight = old
        if fingerprint(student.model) != fp:
            raise RuntimeError("Weight rollback failed")
    tmp.rename(folder)


def verify(arm, result):
    folder = LAB / name(arm)
    weights = read(folder / "export.json")
    initial = read(LAB / task.SOURCE / "export.json")
    fp = weights["digest"]
    treatment = read(folder / "treatment.json")
    info = plan(arm)
    if (
        treatment["plan"] != info
        or result["spec"] != task.spec("small")
        or result["treatment"] != digest(treatment)
        or result["model"] != fp
        or fp == initial["digest"]
        or any(weights[k] != initial[k] for k in ("parameters", "bytes"))
        or len(treatment["loss"]) != EPOCHS * len(task.groups("fit")) // BATCH
        or not all(math.isfinite(v) for v in treatment["loss"])
    ):
        raise ValueError("Mismatch in saved treatment")
    task.hits(result["answers"])
    if arm in pair_labels.ARMS:
        pair_labels.verify(result["heldout"])
    routes = check(read(path(name(arm), FINAL, "direct")), fp, FINAL, "direct")
    if digest(routes) != result["routes"]:
        raise ValueError("Changed route answers")
    for k in ("base", str(info["site"])):
        values = result["repeat"][k]
        if len(values) != len(task.groups("repeat")) or any(
            len(row) != 4 or not all(map(math.isfinite, row)) for row in values
        ):
            raise ValueError("Unmatched replication")
    return routes


def evaluate(arm):
    import torch

    model = name(arm)
    engine, fp = load_checked(model)
    treatment = read(LAB / model / "treatment.json")
    site = treatment["plan"]["site"]
    with torch.inference_mode():
        probe = task.margins(
            engine, task.batch(engine.tok, task.groups("map")[:6])
        ).tolist()
    if treatment["reload"] != probe:
        raise ValueError("Saved weights changed the discovery margins")
    result = {
        "model": fp,
        "spec": task.spec("small"),
        "treatment": digest(treatment),
        "repeat": task.measure(engine, "repeat", [site]),
        "answers": task.free(engine),
        "routes": digest(collect(engine, model, fp, FINAL, "direct")),
    }
    if arm in pair_labels.ARMS:
        result["heldout"] = pair_labels.heldout(engine)
    if fingerprint(engine.model) != fp:
        raise ValueError("Evaluation altered the weights")
    verify(arm, result)
    write(record(arm), result)
    if arm in EXPLICIT:
        from entry_rule import run as entry

        entry(arm, engine)
    print(arm, "test", sum(task.hits(result["answers"])[1]), flush=True)


def job(arm):
    from campaign import Work

    return Work(
        "interchange-fit-" + arm,
        record(arm),
        ("./torch-run", "interchange_fit.py", arm),
        (task.output("small"), task.output("dense")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=(*ARMS, *pair_labels.ARMS))
    a = p.parse_args()
    train(a.arm, plan(a.arm))
    evaluate(a.arm)
