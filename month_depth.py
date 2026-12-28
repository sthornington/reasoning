"""Apply a preselected pair of causal sites at fixed depths on uncut checkpoints."""

import argparse
from hashlib import sha256

import month_trace as m
import order_checkpoint as c
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

SOURCE = ["mlp-23", "mlp-8"]
NAMES = {"student": "3B", "middle": "8B", "dense": "14B"}


def sites(role):
    depth = c.DEPTH[role]
    indices = [round(int(k.split("-")[1]) * (depth - 1) / 25) for k in SOURCE]
    selected = [f"mlp-{j}" for j in indices]
    nearby = [f"mlp-{j + d}" for j in indices for d in (-1, 1)]
    if len(set(selected + nearby)) != 6 or not all(0 < j < depth - 1 for j in indices):
        raise ValueError("Need two distinct neighborhoods")
    return selected, nearby


def marker(role):
    return c.marker(role).with_name("month-depth-" + role + ".json")


def config(role):
    selected, adjacent = sites(role)
    if m.checked(m.SOURCE)["original"]["selected"] != SOURCE:
        raise ValueError("Discovery sites changed")
    return {
        "version": 1,
        "model": list(c.MODELS[role]),
        "layers": c.DEPTH[role],
        "discovery": read(m.marker(m.SOURCE))["digest"],
        "sites": selected,
        "adjacent": adjacent,
        "tokens": m.TOKENS,
        "panels": {p: digest(m.examples(p)) for p in m.PANELS},
        "gains": m.GAINS,
    }


def verify(doc, cfg):
    return m.verify_panels(doc, cfg, cfg["sites"], cfg["adjacent"])


def checked(role):
    return verify(read(marker(role)), config(role))


def run(role):
    import torch

    torch.set_num_threads(2)
    cfg = config(role)
    engine = c.Student(role=role, direct=True)
    engine.model.requires_grad_(False)
    if len(m.z.t.core.layers_of(engine)) != cfg["layers"]:
        raise ValueError("Wrong checkpoint depth")

    def fingerprint():
        h = sha256()
        for site in cfg["sites"]:
            matrix = m.module(engine, site).weight
            if matrix.dtype != torch.bfloat16:
                raise ValueError("Expected original BF16 weights")
            h.update(matrix.detach().contiguous().view(torch.uint8).cpu().numpy())
        return h.digest()

    data = {}
    with torch.no_grad():
        original = fingerprint()
        for p in m.PANELS:
            batch = m.inputs(engine.tok, p)
            if digest([x.tolist() for x in batch]) != cfg["tokens"][p]:
                raise ValueError("Changed tokenized task")
            data[p] = m.probe(engine, batch, cfg["sites"], cfg["adjacent"])
            if fingerprint() != original:
                raise ValueError("Weight restoration failed")
            print(role, p, "verified", flush=True)
    doc = {"spec": cfg, "data": data, "digest": digest(data)}
    verify(doc, config(role))
    write(marker(role), doc)
    checked(role)


def jobs():
    from campaign import Work

    for role in c.DEPTH:
        yield Work(
            "month-depth-" + role,
            marker(role),
            ("./torch-run", "month_depth.py", role),
            (m.marker(m.SOURCE), c.marker(role)),
        )


def summarize(rec):
    late, early = rec["selected"]
    raw = rec["raw"]
    effects = {k: m.effect(raw, v) for k, v in (rec["scan"] | rec["adjacent"]).items()}
    mean, rescue, reverse, _ = effects[late]
    quiet = effects[early][0]
    ctrl = m.effect(raw, rec["control"][late])[-1]
    index = int(late.split("-")[1])
    left, right = [effects[f"mlp-{index + d}"][0] for d in (-1, 1)]
    before, after, gained, lost = m.transitions(raw, rec["scan"][late], 1)
    clean = m.transitions(raw, rec["edits"][early]["lower"], 0)
    edit = m.transitions(raw, rec["edits"][early]["lower"], 1)
    late_low = m.transitions(raw, rec["edits"][late]["lower"], 1)[1]
    early_high = m.transitions(raw, rec["edits"][early]["raise"], 1)[1]
    eligible = before < len(raw["correct"]) // 2

    def outcome(passed, losses):
        if losses:
            return "No"
        return ("Yes" if passed else "No") if eligible else "Ceiling"

    return (
        [
            late,
            early,
            *(f"{v:+.3f}" for v in (rescue, reverse, mean, quiet, ctrl, left, right)),
            "Yes"
            if min(rescue, reverse) > 0 and mean > max(abs(quiet), ctrl)
            else "No",
            "Yes" if mean > max(left, right) else "No",
        ],
        [before, after, gained, lost, outcome(gained > 0, lost)],
        [
            clean[0],
            clean[1],
            clean[3],
            before,
            edit[1],
            edit[3],
            late_low,
            early_high,
            outcome(edit[1] > max(before, late_low, early_high), clean[3] + edit[3]),
        ],
    )


def report():
    tables = [[], [], []]
    details = []
    for role in c.DEPTH:
        if not marker(role).exists():
            continue
        for panel, rec in checked(role).items():
            for table, values in zip(tables, summarize(rec), strict=True):
                table.append(row(NAMES[role], panel, *values))
            raw = rec["raw"]
            arms = [
                (name, site, profile)
                for name in ("scan", "adjacent", "control")
                for site, profile in rec[name].items()
            ]
            arms += [
                (f"×{m.GAINS[key]}", site, profile)
                for site, changes in rec["edits"].items()
                for key, profile in changes.items()
            ]
            for label, site, profile in arms:
                _, distracted, reverse, _ = m.effect(raw, profile)
                details.append(
                    row(
                        NAMES[role],
                        panel,
                        label,
                        site,
                        f"{-reverse:+.3f}",
                        f"{distracted:+.3f}",
                        *m.transitions(raw, profile, 0)[1:],
                        *m.transitions(raw, profile, 1)[1:],
                    )
                )
    if not tables[0]:
        return []
    return [
        "### Do the month interventions transfer to uncut students?",
        "",
        "We [fixed the two relative depths](ACTIVATIONS.md#do-the-month-interventions-transfer-to-uncut-students) using the compressed 2.69B model. Each original checkpoint sees identical tokens on both development panels. Rescue and reverse measure the two directions of the late activation swap. Control measures absolute movement from reversing the comparison. Region requires both directions to work and the mean to exceed the control and the absolute early mean. Peak requires the late mean to beat both neighbors.",
        "",
        "| Model | Panel | Late | Early | Rescue | Reverse | Mean | Early mean | Control | Previous | Next | Region | Peak |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        *tables[0],
        "",
        "When borrowing the late activation from the clean run, count correct choices among 24 distracted prompts. Pass requires a gain without losses. Ceiling means every distracted answer was already correct and the intervention lost no required successes. Any loss fails even at a perfect baseline.",
        "",
        "| Model | Panel | Before | After | Gained | Lost | Pass |",
        "|---|---|---:|---:|---:|---:|---|",
        *tables[1],
        "",
        "Independently weaken the early projection by 25% and count correct tokens out of 24 with no donor. Require more distracted successes than the unedited model, the weakened late projection and the strengthened early projection, with no individual clean or distracted losses. These are supplied-prefix results.",
        "",
        "| Model | Panel | Clean | After | Lost | Distracted | After | Lost | Late ×0.75 | Early ×1.25 | Pass |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *tables[2],
        "",
        "All interventions are reported below. Scan exchanges the two evidence states at a mapped site, adjacent does so at a neighboring site and control exchanges the two comparison directions. Both margin changes here are signed toward the requested month. A positive change favors that month. Count the correct choices out of 24 after the intervention and individual changes from baseline.",
        "",
        "| Model | Panel | Intervention | Layer | Clean Δ | Distracted Δ | Clean | Gained | Lost | Distracted | Gained | Lost |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *details,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=c.DEPTH)
    run(cli.parse_args().role)
