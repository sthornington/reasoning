"""Localize the effect of per-prompt teacher confidence, then transfer only six Q/V edits."""

import argparse
import gc
import random

from core_fit import backbone_of
from distill_answers import store
from evidence_policy import ROOT, action_ids, cases, protocol
from host_snapshot import fingerprint
from inquiry import write
from policy_train import trained
from route_transfer import load_checked, projections, replace_outputs, transplant
from skills_probe import LAB
from transfer import batch, encode
from width_study import SEEDS, read

ARMS = ("top", "random", "norm", "weak")
SCAN = ROOT / "intervention"


def candidate(seed, arm):
    return f"policy_{seed}_move_{arm}"


def choose(effects, magnitudes):
    if len(effects) != 26 or len(magnitudes) != 26:
        raise ValueError("Wrong depth")
    order = sorted(range(26), key=lambda j: -effects[j])
    return {
        "top": order[:6],
        "weak": order[-6:],
        "random": random.Random(4839081).sample(range(26), 6),
        "norm": sorted(range(26), key=lambda j: -magnitudes[j])[:6],
    }


def margins(values, sign):
    """Difference of differences. Separate action selection from reading a measurement."""
    import torch

    # project, relevant, calls remaining, higher value for A, possible action
    z = values.float().reshape(-1, 2, 2, 2, 4)
    fu = z[..., 2] - z[..., 3]
    ab = z[..., 0] - z[..., 1]
    delta = (fu[:, :, 1] - fu[:, :, 0]).mean(-1)
    preference = (ab[:, :, :, 1] - ab[:, :, :, 0]).mean(-1)
    return torch.stack(
        [delta[:, 0] - delta[:, 1], (preference[:, 1] - preference[:, 0]) * sign], 1
    )


def prepare(engine, tag, device="cuda"):
    import torch

    data = cases(tag)
    if len(data) % 8:
        raise RuntimeError("Unpaired probe")
    ids = action_ids(engine.tok)
    inputs = []
    for i in range(0, len(data), 24):
        group = data[i : i + 24]
        observed = [encode(engine.tok, q.training()) for q in group]
        pairs = [(x, y[:1]) for x, y in observed]
        for j in range(0, len(group), 8):
            if any(
                sum(
                    a != b
                    for a, b in zip(pairs[j + k][0], pairs[j + k + 2][0], strict=True)
                )
                != 1
                for k in (0, 1, 4, 5)
            ):
                raise ValueError("Call counterfactual not aligned")
        inputs.append(batch(pairs, engine.tok.pad_token_id, device))
    sign = torch.tensor(
        [1 if q.gold.startswith("A ") else -1 for q in data[5::8]], device=device
    )
    return inputs, sign, ids


def response(engine, prepared):
    import torch

    inputs, sign, ids = prepared
    out = []
    for tokens, (index, pos, _) in inputs:
        h = backbone_of(engine)(input_ids=tokens, use_cache=False).last_hidden_state
        out.append(engine.model.lm_head(h[index, pos])[:, ids])
    return margins(torch.cat(out), sign)


def effect(old, new):
    delta = old - new
    return {
        "fetch": delta[:, 0].mean().item(),
        "read": delta[:, 1].mean().item(),
        "positive": int((delta[:, 0] > 0).sum()),
    }


def contrast_norm(a, b):
    import torch

    return [
        sum(
            torch.linalg.vector_norm(x.weight.float() - y.weight.float()).item() ** 2
            for x, y in zip(left, right, strict=True)
        )
        ** 0.5
        for left, right in zip(a, b, strict=True)
    ]


def scan(guide, control, seed, meta):
    import torch

    soft, shuffled = projections(guide), projections(control)
    if len(soft) != 26 or len(shuffled) != 26:
        raise ValueError("Model depth")
    # All changed weights must belong to the checked Q/V projections.
    with transplant(soft, shuffled, range(26)):
        if fingerprint(guide.model) != meta["shuffled"]:
            raise RuntimeError("Unexpected differences outside Q/V")
    if fingerprint(guide.model) != meta["soft"]:
        raise RuntimeError("Full rollback failed")
    magnitudes = contrast_norm(soft, shuffled)
    discovery = prepare(guide, "map")
    initial = response(guide, discovery)
    changes = []
    for i in range(26):
        with replace_outputs(soft[i], shuffled[i]):
            changes.append(effect(initial, response(guide, discovery)))
    if not torch.equal(initial, response(guide, discovery)):
        raise RuntimeError("Single-site hooks did not roll back")
    proposed = choose([c["fetch"] for c in changes], magnitudes)
    fixed = (
        proposed
        if seed == SEEDS[0]
        else read(SCAN / str(SEEDS[0]) / "scan.json")["selection"]
    )
    data = prepare(guide, "replicate")
    baseline = response(guide, data)
    small = response(control, data)
    groups = {}
    for arm, sites in fixed.items():
        trained_modules = [layer for i in sites for layer in soft[i]]
        control_modules = [layer for i in sites for layer in shuffled[i]]
        with replace_outputs(trained_modules, control_modules):
            removal = effect(baseline, response(guide, data))
        if not torch.equal(baseline, response(guide, data)):
            raise RuntimeError("Joint hooks did not roll back")
        with transplant(shuffled, soft, sites):
            insertion = effect(response(control, data), small)
        if not torch.equal(small, response(control, data)):
            raise RuntimeError("Transfer did not roll back")
        groups[arm] = {"removal": removal, "insertion": insertion}
    return {
        **meta,
        "changes": changes,
        "magnitudes": magnitudes,
        "selection": fixed,
        "proposed": proposed,
        "groups": groups,
        "full": effect(baseline, small),
    }


def run(seed):
    import torch

    guide, soft_id = load_checked(trained(seed, "soft"))
    control, other_id = load_checked(trained(seed, "shuffled"))
    soft, shuffled = projections(guide), projections(control)
    meta = {
        "map": protocol("map"),
        "replicate": protocol("replicate"),
        "soft": soft_id,
        "shuffled": other_id,
    }
    recipe = read(LAB / trained(seed, "soft") / "policy.json")
    alternate = read(LAB / trained(seed, "shuffled") / "policy.json")
    if {**recipe, "arm": "shuffled"} != alternate:
        raise ValueError("Training conditions changed")
    folder = SCAN / str(seed)
    with torch.no_grad():
        if not (folder / "scan.json").is_file():
            write(folder / "scan.json", scan(guide, control, seed, meta))
        record = read(folder / "scan.json")
        if any(record[k] != v for k, v in meta.items()):
            raise ValueError("Changed scan")
        for arm, sites in record["selection"].items():
            label = candidate(seed, arm)
            package = {**recipe, "arm": arm, "sites": sites, "parents": meta}
            if (LAB / label / "policy.json").exists():
                if read(LAB / label / "policy.json") != package:
                    raise ValueError("Conflicting edit")
                continue
            with transplant(shuffled, soft, sites):
                path = LAB / (label + ".partial")
                path.mkdir(exist_ok=True)
                store(control, path)
                write(
                    path / "width.json",
                    read(LAB / trained(seed, "soft") / "width.json"),
                )
                write(path / "policy.json", package)
                path.rename(LAB / label)
            gc.collect()
            if fingerprint(control.model) != other_id:
                raise RuntimeError("Failed weight rollback")
        if (
            fingerprint(guide.model) != soft_id
            or fingerprint(control.model) != other_id
        ):
            raise RuntimeError("Changed original parameters")
        write(folder / "rollback.json", meta)


def jobs(seed):
    from campaign import Work

    rollback = SCAN / str(seed) / "rollback.json"
    refs = tuple(LAB / trained(seed, a) / "policy.json" for a in ("soft", "shuffled"))
    if seed != SEEDS[0]:
        refs += (SCAN / str(SEEDS[0]) / "rollback.json",)
    yield Work(
        f"policy-scan-{seed}",
        rollback,
        ("./torch-run", "policy_intervention.py", str(seed)),
        refs,
    )
    for arm in ARMS:
        label = candidate(seed, arm)
        yield Work(
            f"eval-{label}",
            ROOT / label / "complete.json",
            ("./torch-run", "policy_eval.py", label),
            (rollback,),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    run(parser.parse_args().seed)
