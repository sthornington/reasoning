"""Aggregate predicted changes, actual interventions and deployment costs."""

import random
from statistics import mean

import rule_protect as p
from followups import row

LABELS = {"base": "2.69B recipient", "parent": "Rank eight parent", **p.r.PROTECT}


def effects(base, trial):
    changes = [y - x for x, y in zip(base["margin"], trial["margin"], strict=True)]
    if len(changes) != 48:
        raise ValueError("Incomplete measurement pair")
    return mean(changes[::2]), mean(changes[1::2])


def interval(base, trial, draws=2000):
    """The independent catalog is sorted by topic, comparison, then evidence."""
    shifts = [y - x for x, y in zip(base["margin"], trial["margin"], strict=True)]
    if len(shifts) != 48:
        raise ValueError("Incomplete replication")
    topics = [
        (a - b + c - d) / 2
        for a, b, c, d in zip(*(shifts[j::4] for j in range(4)), strict=True)
    ]
    rng = random.Random(617245)
    values = sorted(mean(rng.choices(topics, k=12)) for _ in range(draws))
    return f"{values[draws // 40]:+.3f} to {values[-1 - draws // 40]:+.3f}"


def measurements(data):
    deployment, singles = [], []
    for name in p.PANELS:
        panel = data["panels"][name]
        for key, label in LABELS.items():
            trial = panel[key]["all"] if key in p.r.PROTECT else panel[key]
            missing, seen = effects(panel["parent"], trial)
            band = (
                interval(panel["parent"], trial)
                if name == "independent" and key != "parent"
                else "–"
            )
            deployment.append(
                row(
                    name.capitalize(),
                    label,
                    f"{missing:+.3f}",
                    f"{seen:+.3f}",
                    f"{missing - seen:+.3f}",
                    band,
                    sum(trial["start"][::2]),
                    sum(trial["start"][1::2]),
                )
            )
    for entry in data["layers"]:
        site = entry["site"]
        for key, info in entry["predicted"].items():
            actual = []
            for name in p.PANELS:
                panel = data["panels"][name]
                actual.append(effects(panel["parent"], panel[key][str(site)]))
            numbers = [info["missing"], info["seen"], *(v for a in actual for v in a)]
            singles.append(
                row(
                    site,
                    LABELS[key],
                    f"{info['removed']:.3%}",
                    *(f"{v:+.3f}" for v in numbers),
                )
            )
    return deployment, singles


def calls(independent):
    """Match the actual deployed queries to the reconstructed first tokens."""
    import gate_trial as g
    from restore_web_report import outcomes

    for tag, label in LABELS.items():
        k = {"base": p.r.BASE, "parent": p.PARENT}.get(tag, tag)
        if not g.marker(k, "direct").exists():
            continue
        scores, data = g.checked_run(k, "direct")
        trial = independent[tag]
        if tag in p.r.PROTECT:
            trial = trial["all"]
        values = outcomes(g.panel(), data["rows"], trial["start"])
        if values[-1] != sum(c == "card" for _, c, _ in scores["first"]):
            raise ValueError("Wrong month alignment")
        final = sum(c == "card" for _, c, _ in scores["minimal"])
        yield row(label, *values, final)


def report():
    if not p.DONE.exists():
        return []
    data = p.checked()
    comparison, layers = measurements(data)
    costs = []
    for k, info in {"parent": p.f.checked(p.PARENT), **data["files"]}.items():
        error = (
            max((v["predicted"][k]["error"] for v in data["layers"]), default=0)
            if k != "parent"
            else None
        )
        costs.append(
            row(
                LABELS[k],
                info["rank"],
                f"{info['adapter_parameters']:,}",
                f"{info['bytes']:,}",
                "–" if error is None else f"{error:.4%}",
            )
        )
    return [
        "### Can removing a single direction per layer recover search?",
        "",
        "The [projection test](ACTIVATIONS.md#can-we-remove-the-part-of-an-adapter-that-suppresses-search) uses the original rank-eight adapter trained at four selected sites. Search removes the output direction predicted to increase the difference between missing and supplied measurements most. Low sensitivity removes the direction with the smallest absolute predicted change. SVD removes the least energetic singular component of the weight change. Each export uses the same 2.69B recipient.",
        "",
        "Missing and Supplied give changes from the parent in the logit margin for starting a web call over the strongest alternative. Contrast subtracts Supplied from Missing. Starts count the 24 cases of each type where a web prefix led on the first token in the reconstructed model. A prefix alone cannot complete a call. The [deployed tool results](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) measure complete responses.",
        "",
        "All three files were frozen before checking the separate catalog. The 95% intervals resample its twelve topics 2,000 times with both comparison directions kept together. Earlier results from this catalog motivated the intervention, so this is a development check.",
        "",
        "| Catalog | File | Missing | Supplied | Contrast | 95% interval | Starts missing /24 | Starts supplied /24 |",
        "|---|---|---:|---:|---:|---|---:|---:|",
        *comparison,
        "",
        "On the same 24 missing measurements from the independent catalog, compare the predicted first token with direct generation from the deployed file. Overlap counts a predicted start and a valid call on the same request. Invalid counts predicted starts followed by an invalid first response. Solved requires the correct lookup and a grounded answer.",
        "",
        "| File | Starts | Calls | Overlap | Invalid | Correct month | Solved |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *calls(data["panels"]["independent"]),
        "",
        "Each row below changes only the named layer. Removed is the fraction of squared weight change discarded there. Predicted effects use the derivative on the selection prompts. The other columns use the actual export, keeping the parent active at the other three sites.",
        "",
        "| Layer | File | Removed | Predicted missing | Predicted supplied | Selection missing | Selection supplied | Independent missing | Independent supplied |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *layers,
        "",
        "These costs cover just the attached adapter. Error is the largest relative Frobenius error at any site when reconstructing the parent from the rounded retained and discarded factors. All four edits together had to reproduce their outputs after reload and restore the exact starting state on rollback.",
        "",
        "| File | Rank | Parameters | Bytes | Reconstruction error |",
        "|---|---:|---:|---:|---:|",
        *costs,
        "",
    ]
