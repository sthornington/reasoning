"""Train at a frozen six-layer window and test each saved model with and without revisiting it."""

import argparse
from statistics import mean
from string import ascii_uppercase
from types import SimpleNamespace

import route_shift
from depth_exchange import batches, checked, directory
from distill_answers import store
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from loop_trial import GAIN, SPAN, STARTS, layout, verify_cache
from relay_edit import logits
from relay_study import DIRECT, ROOT, check, collect, panel, path, protocol, source
from route_memory import ARMS as MEMORY
from route_memory import description as memory_description
from route_memory import lessons, sequence
from route_targets import ARMS as INTERNAL
from route_targets import assignments, description, guidance
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import fit, low_rank
from width_study import SEEDS, read

FIT = "depth_fit"
FINAL = "depth_final"
EARLY = {"weakquick": "quick", "weakshift": "shift", "weakpermuted": "permuted"}
ARMS = {
    "mapped": "Deliberating answers",
    "quick": "Direct answers",
    **route_shift.ARMS,
    "shared": "Deliberating answers, repeated training",
    "weak": "Deliberating answers, weak window",
    "key": "Answer keys",
    "weakquick": "Early layers, direct answers",
    "weakshift": "Early layers, even and odd stops",
    "weakpermuted": "Early layers, even stops relabeled",
    **INTERNAL,
    **MEMORY,
}
SETTINGS = {"rank": 8, "lr": 0.00035, "batch": 12, "epochs": 3}
LAYOUTS = ("plain", "repeat")


def model(seed, arm):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("Unknown depth edit")
    return f"stepfit_{seed}_{arm}"


def candidates(seed):
    return {model(seed, k): v for k, v in ARMS.items()}


def matched(quick, long):
    labels = {k: [] for k in ("mapped", "quick", "key")}
    for q, a, b in zip(panel(FIT), quick, long, strict=True):
        if q.uid != a["uid"] or q.uid != b["uid"]:
            raise ValueError("Unmatched teacher responses")
        if all(
            r["done"] and len(r["answer"]) == 1 and r["answer"] in ascii_uppercase
            for r in (a, b)
        ):
            for arm, value in (
                ("mapped", b["answer"]),
                ("quick", a["answer"]),
                ("key", q.gold),
            ):
                labels[arm].append({"system": DIRECT, "user": q.prompt, "gold": value})
    if not labels["key"]:
        raise ValueError("No shared teacher labels")
    return labels


def supervision():
    fp = path_for("teacher").name
    return matched(
        *(
            check(read(path("teacher", FIT, m)), fp, FIT, m)
            for m in ("direct", "deliberating")
        )
    )


def params(seed, arm):
    scan = checked(seed)
    start = scan["window"]
    if arm == "weak" or arm in EARLY:
        discovery = checked(SEEDS[0])["discovery"]
        start = min(
            (i for i in STARTS if i != start),
            key=lambda k: abs(mean(discovery[str(k)]["depth"])),
        )
    info = {
        "source": scan["info"]["model"],
        "scan": digest(scan),
        "seed": seed,
        "arm": arm,
        "start": start,
        "span": SPAN,
        "gain": GAIN,
        "final": protocol(FINAL),
    }
    if arm != "base":
        model(seed, arm)
        targets = supervision()
        treatment = EARLY.get(arm, arm)
        rows = targets.get(treatment, targets["mapped"])
        info.update(
            teacher=path_for("teacher").name,
            labels=digest(rows),
            used=len(rows),
            settings=SETTINGS,
            mode="repeat" if arm == "shared" else "plain",
            fit=protocol(FIT),
        )
        if arm in INTERNAL:
            info["internal"] = description(assignments(rows, arm))
        if treatment in route_shift.ARMS:
            info["rewrite"] = route_shift.description(rows, treatment)
        if arm in MEMORY:
            info["memory"] = memory_description(lessons(rows, arm))
    return info


def replay(engine, info):
    import torch

    x, y = next(batches(engine.tok, "depth_rep"))
    result = {}
    with torch.inference_mode():
        for mode in LAYOUTS:
            with layout(engine, info["start"], mode):
                # Save the candidate logits only on a disjoint replication batch.
                values = logits(engine, x)
                result[mode] = values[:, y].cpu().tolist()
    return result


def train(seed, arm):
    import torch

    info = params(seed, arm)
    targets = supervision()
    treatment = EARLY.get(arm, arm)
    rows = targets.get(treatment, targets["mapped"])
    if digest(rows) != info["labels"]:
        raise ValueError("Wrong depth labels")
    if arm in MEMORY:
        rows = lessons(rows, arm)
        if memory_description(rows) != info["memory"]:
            raise ValueError("Changed working tokens")
    engine, fp = load_checked(source(seed))
    if fp != info["source"]:
        raise ValueError("Wrong depth source")
    training_rows = (
        route_shift.training(
            engine.tok, rows, treatment, info["rewrite"], SETTINGS["epochs"]
        )
        if treatment in route_shift.ARMS
        else rows * SETTINGS["epochs"]
    )
    engine.model.requires_grad_(False)
    before = replay(engine, info)
    name = model(seed, arm)
    tmp = LAB / (name + ".partial")
    tmp.mkdir(exist_ok=True)
    old = []
    handles = []
    torch.manual_seed(seed)
    config = SimpleNamespace(seed=seed, **SETTINGS)
    try:
        with layout(engine, info["start"], info["mode"]) as original:
            adapters = []
            for i in range(info["start"], info["start"] + SPAN):
                layer = original[i]
                for proj in (layer.self_attn.q_proj, layer.self_attn.v_proj):
                    old.append((proj, proj.weight))
                    adapters.append(low_rank(proj, config.rank, handles=handles))
            with guidance(engine, info, rows) as auxiliary:
                merges = fit(
                    engine,
                    training_rows,
                    config,
                    adapter_layers=[],
                    extra_adapters=adapters,
                    token_loss=auxiliary,
                    encoder=sequence if arm in MEMORY else None,
                )
        for merge in merges:
            merge()
        after = replay(engine, info)
        store(engine, tmp)
        ref = read(LAB / source(seed) / "export.json")
        result = read(tmp / "export.json")
        if result["digest"] == fp or any(
            result[k] != ref[k] for k in ("bytes", "parameters")
        ):
            raise ValueError("No depth edit or size changed")
        write(tmp / "width.json", read(LAB / source(seed) / "width.json"))
    finally:
        for h in handles:
            h.remove()
        for module, weight in old:
            module.weight = weight
        if fingerprint(engine.model) != fp or before != replay(engine, info):
            raise RuntimeError("Depth source rollback failed")
    write(
        tmp / "depth_fit.json",
        {"spec": info, "model": result["digest"], "replicate": after},
    )
    tmp.rename(LAB / name)


def label(seed, arm):
    return source(seed) if arm == "base" else model(seed, arm)


def sample_name(seed, arm, mode):
    if mode not in LAYOUTS:
        raise ValueError("Unknown layout")
    return label(seed, arm) + "-final-" + mode


def marker(seed, arm):
    return ROOT / label(seed, arm) / "depth-fit-check.json"


def verify(seed, arm):
    info = params(seed, arm)
    ref = read(LAB / label(seed, arm) / "export.json")
    if arm != "base":
        saved = read(LAB / label(seed, arm) / "depth_fit.json")
        if saved["model"] != ref["digest"] or saved["spec"] != info:
            raise ValueError("Depth model settings changed")
    elif ref["digest"] != info["source"]:
        raise ValueError("Wrong starting model")
    return {"model": ref["digest"], "spec": info}


def evaluate(seed, arm):
    name = label(seed, arm)
    meta = verify(seed, arm)
    engine, fp = load_checked(name)
    if fp != meta["model"]:
        raise ValueError("Wrong depth weights")
    if (
        arm != "base"
        and replay(engine, meta["spec"])
        != read(LAB / name / "depth_fit.json")["replicate"]
    ):
        raise RuntimeError("Depth reload mismatch")
    for mode in LAYOUTS:
        with layout(engine, meta["spec"]["start"], mode):
            verify_cache(engine)
            collect(engine, sample_name(seed, arm, mode), fp, FINAL, "direct")
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Depth evaluation changed model")
    write(marker(seed, arm), meta)


def jobs(seed):
    from campaign import Work

    scan = directory(seed) / "complete.json"
    for arm in ("base", *ARMS):
        name = label(seed, arm)
        deps = (scan,)
        if arm != "base":
            saved = LAB / name / "depth_fit.json"
            yield Work(
                "fit-steps-" + name,
                saved,
                ("./torch-run", "depth_fit.py", str(seed), arm),
                (
                    scan,
                    marker(seed, "base"),
                    path("teacher", FIT, "direct"),
                    path("teacher", FIT, "deliberating"),
                ),
            )
            deps = (saved,)
        yield Work(
            "check-steps-" + name,
            marker(seed, arm),
            ("./torch-run", "depth_fit.py", str(seed), arm, "--check"),
            deps,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("arm", choices=["base", *ARMS])
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    (evaluate if a.check else train)(a.seed, a.arm)
