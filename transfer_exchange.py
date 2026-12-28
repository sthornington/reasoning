"""Test paired projection selection on independent BF16 checkpoints at native depth."""

import argparse
import math
from contextlib import contextmanager

import exchange_answers as answers
import projection_exchange as x
import refit_transfer as r
from inquiry import write
from skills_probe import digest
from width_study import read

tr = r.tr
ARMS = {
    "intact": "Intact",
    "cut": "Cut",
    "selected": "Exchange",
    "quiet": "Quiet",
    "plain": "Error only",
    "full": "All refits",
}
STAGES = ("scan", "generation")
BUDGET = 768


def marker(role, stage="scan"):
    if role not in tr.LABELS or stage not in STAGES:
        raise ValueError("Unknown transfer experiment")
    return tr.marker(role).with_name(f"exchange-{stage}.json")


def config(role, stage):
    marker(role, stage)
    cfg = {
        "protocol": 1,
        "base": r.spec(role),
        "stage": stage,
        "panels": [s[2] for s in x.PANELS.values()],
        "cases": digest(answers.cases()),
    }
    if stage == "generation":
        cfg.update(
            {"scan": digest(read(marker(role))), "budget": BUDGET, "batch": r.BATCH}
        )
    return cfg


def ranges(depth):
    if depth < 8:
        raise ValueError("Each depth range requires a separate control")
    return tuple((i * depth // 4, (i + 1) * depth // 4) for i in range(4))


def selections(panel, depth):
    bounds = ranges(depth)
    selected, quiet = x.select(panel, bounds)
    plain = [
        min(range(a, b), key=lambda i: x.error(panel, panel["layers"][str(i)][0]))
        for a, b in bounds
    ]
    return {
        "cut": [],
        "selected": selected,
        "quiet": quiet,
        "plain": plain,
        "full": list(range(depth)),
    }


def exact_inputs(engine):
    # Use the model's native deliberation template and verify its unpadded tokens.
    prompts = []
    for case in answers.cases():
        text = engine.tok.apply_chat_template(
            [
                {"role": "system", "content": answers.live.DIRECT + engine.guidance},
                {"role": "user", "content": case.prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(text + "[THINK]")
    ids = engine.tok(
        prompts, padding=True, add_special_tokens=False, return_tensors="pt"
    )
    answers.validate_tokens(
        [
            row[mask.bool()].tolist()
            for row, mask in zip(ids["input_ids"], ids["attention_mask"], strict=True)
        ]
    )


@contextmanager
def install(layers, matrices, indices):
    """Place only the selected outputs and restore their original tensors on all paths."""
    import torch

    if len(indices) != len(set(indices)) or any(
        i not in range(len(layers)) for i in indices
    ):
        raise ValueError("Bad output selection")
    saved = []
    try:
        for i in indices:
            module = layers[i].mlp.down_proj
            w = module.weight
            value = matrices[i]
            if value.shape != w.shape or value.dtype != w.dtype:
                raise ValueError("Changed projection layout")
            saved.append((module, w))
            module.weight = torch.nn.Parameter(value, requires_grad=False)
        yield
    finally:
        for module, previous in reversed(saved):
            module.weight = previous


def fit(layers, arrays):
    # Release each calibration array immediately after the corresponding fit.
    result = []
    for i, layer in enumerate(layers):
        w = layer.mlp.down_proj.weight
        fixed, target = arrays[i]
        result.append(r.r.fit(fixed.to(w.device), w, target.to(w.device)).to(w.dtype))
        arrays[i] = None
    return result


def generate(engine):
    import torch

    torch.cuda.reset_peak_memory_stats()
    trial = r.generate(engine, answers.cases(), BUDGET)
    r.outcome(trial, answers.cases(), BUDGET)
    return {
        "answers": trial,
        "parameters": tr.count(engine),
        "peak": torch.cuda.max_memory_allocated(),
    }


def trial(role, engine, previous=None):
    import torch

    base = tr.config(role)
    info = tr.checked(role)
    body = tr.core.backbone_of(engine)
    depth = len(body.layers)
    if depth != base["layers"] or tr.count(engine) != info["original"]:
        raise ValueError("Checkpoint geometry changed")
    exact_inputs(engine)
    panels = x.panels(engine.tok, "cuda")
    direct = panels["repeat"]
    intact = {key: x.forward(body, payload) for key, payload in panels.items()}
    refs = {key: x.differences(v) for key, v in intact.items()}
    batches = tr.batches(engine)
    _, indices = tr.calibrate(engine, batches["fit"], base)
    del _
    keep = indices["cut"]
    ids, points = x.t.calibration(engine.tok, "cuda")
    pos = x.r.pg.sample_points(points[1][-len(ids) :])
    arrays = r.capture(engine, ids, pos, keep)
    control = tr.probe(engine, batches)
    if previous is not None:
        output = {"intact": generate(engine)}
    with tr.sliced(body.layers, keep, base):
        if tr.count(engine) != info["narrowed"]:
            raise ValueError("Changed cut budget")
        probe = tr.probe(engine, batches)
        if tr.p.compare(probe, control, probe) != info["scores"]["cut"]:
            raise ValueError("Earlier cut did not reproduce")
        prior = x.forward(body, direct)
        matrices = fit(body.layers, arrays)
        if previous is None:
            first = x.screen(
                body, panels["discover"], refs["discover"], matrices, list(range(depth))
            )
            plans = selections(first, depth)
            sites = sorted(plans["selected"] + plans["quiet"])
            print(
                role,
                "Locked",
                plans["selected"],
                plans["quiet"],
                plans["plain"],
                flush=True,
            )
            second = x.screen(body, direct, refs["repeat"], matrices, sites)
            output = {"discover": first, "repeat": second, "plans": plans, "losses": {}}
        else:
            plans = previous["plans"]
            second = previous["repeat"]
        if second["energy"] != refs["repeat"].square().sum(1).tolist() or second[
            "cut"
        ] != x.losses(prior, refs["repeat"]):
            raise ValueError("Unmatched cut response")
        seen = {}
        for arm, sites in plans.items():
            with install(body.layers, matrices, sites):
                losses = x.losses(x.forward(body, direct), refs["repeat"])
                if previous is None:
                    output["losses"][arm] = losses
                    print(role, arm, x.error(second, losses), flush=True)
                else:
                    if losses != previous["losses"][arm]:
                        raise ValueError(
                            "Activation decisions and generation do not match"
                        )
                    signature = tuple(sites)
                    if signature not in seen:
                        seen[signature] = generate(engine)
                    output[arm] = seen[signature]
                    print(
                        role,
                        arm,
                        len(
                            r.outcome(output[arm]["answers"], answers.cases(), BUDGET)[
                                1
                            ]
                        ),
                        flush=True,
                    )
            if not torch.equal(prior, x.forward(body, direct)):
                raise ValueError("Failed cut restoration")
        del matrices
    tr.same(control, tr.probe(engine, batches))
    if tr.count(engine) != info["original"] or not torch.equal(
        intact["repeat"], x.forward(body, direct)
    ):
        raise ValueError("Failed checkpoint restoration")
    return output


def validate_scan(data, depth):
    first, second = data["discover"], data["repeat"]
    plans = selections(first, depth)
    if (
        data["plans"] != plans
        or set(data["losses"]) != set(plans)
        or second["cut"] != data["losses"]["cut"]
    ):
        raise ValueError("Selection mismatch")
    for panel, size, sites in (
        (first, 16, range(depth)),
        (second, 32, plans["selected"] + plans["quiet"]),
    ):
        if (
            set(panel["layers"]) != {str(i) for i in sites}
            or len(panel["energy"]) != size
            or any(not 0 < v < math.inf for v in panel["energy"])
        ):
            raise ValueError("Unmatched scan")
        for i in sites:
            x.score(panel, i)
    for values in data["losses"].values():
        x.error(second, values)
    if (
        plans["selected"] == plans["plain"]
        and data["losses"]["selected"] != data["losses"]["plain"]
    ):
        raise ValueError("Identical edits have different effects")


def verify(role, stage, doc):
    data = doc["data"]
    if doc["config"] != config(role, stage) or doc["digest"] != digest(data):
        raise ValueError("Unmatched checkpoint measurement")
    if stage == "scan":
        validate_scan(data, tr.config(role)["layers"])
    else:
        scan = checked(role)
        info = read(tr.marker(role))["data"]
        if set(data) != set(ARMS):
            raise ValueError("Incomplete comparison")
        seen = {}
        for arm, item in data.items():
            r.outcome(item["answers"], answers.cases(), BUDGET)
            if (
                item["peak"] <= 0
                or item["parameters"]
                != info["original" if arm == "intact" else "narrowed"]
            ):
                raise ValueError("Wrong deployment size")
            if arm != "intact":
                signature = tuple(scan["plans"][arm])
                if seen.setdefault(signature, item) != item:
                    raise ValueError("Identical edits produced different records")
    return data


def checked(role, stage="scan"):
    return verify(role, stage, read(marker(role, stage)))


def run(role, stage):
    import torch

    cfg = config(role, stage)
    torch.set_num_threads(2)
    engine = tr.Student(role=role, thinking=True, direct=True)
    engine.model.requires_grad_(False)
    with torch.no_grad():
        data = trial(role, engine, checked(role) if stage == "generation" else None)
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(role, stage, doc)
    write(marker(role, stage), doc)
    checked(role, stage)


def job(role, stage="scan"):
    from campaign import Work

    deps = [r.marker(role)]
    if stage == "generation":
        deps.extend([marker(role), answers.marker("teacher")])
    return Work(
        f"transfer-exchange-{stage}-{role}",
        marker(role, stage),
        ("./torch-run", "transfer_exchange.py", role, stage),
        tuple(deps),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=tr.LABELS)
    cli.add_argument("stage", choices=STAGES)
    args = cli.parse_args()
    run(args.role, args.stage)
