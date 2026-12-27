"""Joint view of route retention and autonomous research after projected edits."""

import math
from statistics import mean

import condition_study as tools
from condition_report import score
from depth_fit import FINAL, label, sample_name
from followups import row, wins
from infer import path_for
from policy_public import MODES
from policy_public import label as public
from relay_report import depth_scores
from relay_study import check, panel, path
from research_trial import OUT
from route_protect import ARMS, BASE, SEED, done, name, spec
from skills_probe import digest
from width_study import read


def validate(arm):
    entry = read(done(arm))
    record = read(BASE / arm / "weights.json")
    cfg = spec(arm)
    if (
        record["spec"] != cfg
        or read(BASE / arm / "inputs.json") != cfg
        or record["model"] in cfg["sources"].values()
        or read(BASE / arm / "fingerprint.json") != record["model"]
        or entry["weights"] != digest(record)
    ):
        raise ValueError("Stale or unverified projection edit")
    for mode in MODES:
        results = read(OUT / public(name(arm)) / (mode + ".json"))
        if (
            entry["public"][mode] != digest(results)
            or results["digest"] != cfg["snapshots"][mode]
        ):
            raise ValueError("Changed MCP intervention")
    values = record["ratios"]
    if len(values) != 2 * len(cfg["layers"]) or any(
        len(r) != 3 or not all(math.isfinite(v) and v >= 0 for v in r) for r in values
    ):
        raise ValueError("Invalid intervention ratios")
    return record["model"], [mean(col) for col in zip(*values, strict=True)]


def results():
    out = [
        "### Can the early route edit spare tool decisions?",
        "",
        "The [weight projection test](ACTIVATIONS.md#can-the-early-route-edit-spare-existing-tool-behavior) removes the part of the early edit that acts on 32 leading input directions per layer, estimated from report prompts. Compare with 32 random directions and a scalar reduction matching the targeted update norm before rounding. These temporary BF16 edits have no access to a domain label at inference.",
        "",
    ]
    if not any(done(a).is_file() for a in ARMS):
        return out + ["The paired checks have not finished.", ""]
    ratios = []
    rows = []
    deltas = []
    refs = spec("protect")["sources"]
    records = {}
    identities = set(refs.values())
    names = {"teacher": "120B", "base": "Starting student", "weak": "Early fit", **ARMS}
    for arm, title in names.items():
        mode = "direct"
        if arm in ARMS:
            if not done(arm).is_file():
                continue
            model = name(arm)
            route = model
            fp, measure = validate(arm)
            if fp in identities:
                raise ValueError("Identical interventions")
            identities.add(fp)
            ratios.append(row(title, *(f"{v * 100:.2f}" for v in measure)))
        elif arm == "teacher":
            fp = path_for("teacher").name
            model = route = "teacher"
            mode = "deliberating"
        else:
            fp = refs[arm]
            model = label(SEED, arm)
            route = sample_name(SEED, arm, "plain")
        answers = check(read(path(route, FINAL, mode)), fp, FINAL, mode)
        stages = depth_scores(answers, FINAL)
        sets = [v[0] for v in stages.values()]
        paths = {
            r["uid"]
            for r, q in zip(answers, panel(FINAL), strict=True)
            if r["done"] and r["answer"] == q.gold
        }
        decisions = tools.check(
            read(tools.file(model, "test", mode)), "test", mode, fp
        )["rows"]
        _, claims, _, correct, projects = score(decisions)
        folder = model if arm == "teacher" else public(model)
        mcp = []
        for key in MODES:
            reference = read(OUT / "teacher" / (key + ".json"))
            scored = read(OUT / folder / (key + ".json"))
            if scored["digest"] != reference["digest"] or [
                r["uid"] for r in scored["rows"]
            ] != [r["uid"] for r in reference["rows"]]:
                raise ValueError("Different public sources")
            mcp.append(wins(scored["rows"]))
        records[arm] = [paths, correct, *mcp]
        rows.append(
            row(
                title,
                *(len(s) for s in sets),
                len(paths),
                len(set.intersection(*sets)),
                len(correct),
                len(projects),
                claims,
                *(len(s) for s in mcp),
            )
        )
    for arm in ARMS:
        if arm not in records:
            continue
        for reference in [
            "teacher",
            "base",
            "weak",
            *(["random", "scale"] if arm == "protect" else []),
        ]:
            if reference in records:
                deltas.append(
                    row(
                        names[arm],
                        names[reference],
                        *(
                            f"{len(x - y)} / {len(y - x)}"
                            for x, y in zip(
                                records[arm], records[reference], strict=True
                            )
                        ),
                    )
                )
    return out + [
        "Percent remaining averages the norm ratio over 12 matrices. Weights measures the update relative to the original fit. Calibration and Replication measure the change to the projected features on two sets of 256 original inputs relative to the change from the original fit. The model can encounter different inputs when all layers run together.",
        "",
        "| Edit | Weights % | Calibration % | Replication % |",
        "|---|---:|---:|---:|",
        *ratios,
        "",
        "Teacher uses deliberation on routes and report decisions, and direct answers on the public MCP benchmark. Students use direct generation. Four stops each have 72 questions. All requires all stops on the same start. Reports counts 384 decisions, Complete counts 24 projects and Claims counts unsupported choices. The final three columns count public decisions out of 24. Only Independent requires unaided control of both tools.",
        "",
        "| Model | Two | Four | Five | Six | Total | All | Reports | Complete | Claims | Independent | Supplied | Staged |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Each entry counts gained / lost individual successes against that reference. All comparisons reuse development cases. Only interventions with verified source fingerprints and logit recovery are shown.",
        "",
        "| Edit | Reference | Routes | Reports | Independent | Supplied | Staged |",
        "|---|---|---:|---:|---:|---:|---:|",
        *deltas,
        "",
    ]
