"""Aggregate predicted changes, actual interventions and deployment costs."""

import random
from statistics import mean

import rule_blend_report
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


def calls(independent, labels=LABELS):
    """Match the actual deployed queries to the reconstructed first tokens."""
    import gate_trial as g
    from restore_web_report import outcomes

    for tag, label in labels.items():
        k = {"base": p.r.BASE, "parent": p.PARENT}.get(tag, tag)
        if not g.marker(k, "direct").exists():
            continue
        scores, data = g.checked_run(k, "direct")
        trial = independent[tag]
        if tag in p.r.ALL:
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
        *matched_report(data),
        *rule_blend_report.report(),
    ]


def matched_report(reference):
    import rule_match as m

    if not m.DONE.exists():
        return []
    matched = m.checked()
    labels = {p.SEARCH: LABELS[p.SEARCH], **p.r.MATCH}
    edits, margins, differences = [], [], []
    for layer in matched["layers"]:
        for key, label in labels.items():
            v = layer["predicted"][key]
            edits.append(
                row(
                    layer["site"],
                    label,
                    f"{v['removed']:.4%}",
                    f"{v['rounded_removed']:.4%}",
                    f"{v['overlap']:.4f}",
                    *(f"{x:+.4f}" for x in v["likelihood"]),
                )
            )
    panels = {}
    for name in p.PANELS:
        panel = {**reference["panels"][name], **matched["panels"][name]}
        panels[name] = panel
        for key, label in labels.items():
            score = panel[key]["all"]
            missing, seen = effects(panel["parent"], score)
            margins.append(
                row(
                    name.capitalize(),
                    label,
                    f"{missing:+.3f}",
                    f"{seen:+.3f}",
                    f"{missing - seen:+.3f}",
                    sum(score["start"][::2]),
                    sum(score["start"][1::2]),
                )
            )
        if name == "independent":
            for target, control in ((p.SEARCH, m.MIRROR), (m.COMMAND, m.FLIP)):
                before, after = panel[control]["all"], panel[target]["all"]
                missing, seen = effects(before, after)
                differences.append(
                    row(
                        labels[target],
                        f"{missing:+.3f}",
                        f"{seen:+.3f}",
                        f"{missing - seen:+.3f}",
                        interval(before, after),
                    )
                )
    sizes = {
        (v["adapter_parameters"], v["bytes"])
        for v in [reference["files"][p.SEARCH], *matched["files"].values()]
    }
    if len(sizes) != 1:
        raise ValueError("Unmatched deployment sizes")
    count, size = sizes.pop()
    reruns = []
    for entry in matched["layers"]:
        ref = entry["predicted"][p.SEARCH]
        reruns.append(
            row(
                entry["site"],
                "Yes" if ref["identical"] else "No",
                f"{ref['rerun_error']:.6%}",
                f"{ref['alignment']:.8f}",
            )
        )
    return [
        "### Does the choice of direction matter at equal removal energy?",
        "",
        f"The [matched experiment](ACTIVATIONS.md#can-a-complete-command-survive-the-weight-edit) uses {count:,} adapter parameters in {size:,} bytes per file. Search selects a direction using the preference for the first token. Whole command uses average log probability over the entire web request and the answer with evidence provided.",
        "",
        "The first attempt to regenerate the original search adapter stopped when a factor differed. We used the frozen original for every comparison and required identical first-token margins and decisions on replay of both catalogs. Separately we repeated the gradient calculation. Error compares the repeated weight change with the saved change in relative Frobenius norm. Alignment is the absolute cosine between the new direction and the missing output direction inferred from the saved factors.",
        "",
        "| Layer | Identical factors | Error | Alignment |",
        "|---:|---|---:|---:|",
        *reruns,
        "",
        "Each sign control preserves the amount of weight change removed. For the frozen search file, we reflected both factors in corresponding singular bases that leave the parent update unchanged. Before and After are the percentages of the original squared change removed before and after rounding the new files. Overlap is the absolute cosine between the two removed directions, with one indicating no separation. Command and Reading are predicted changes in mean log probability, in natural log units per token, on the selection prompts.",
        "",
        "| Layer | File | Before | After | Overlap | Command | Reading |",
        "|---:|---|---:|---:|---:|---:|---:|",
        *edits,
        "",
        "The first-token margin uses the same missing and supplied evidence conditions as the original projection. Differences below are relative to the parent.",
        "",
        "| Catalog | File | Missing | Supplied | Contrast | Starts missing /24 | Starts supplied /24 |",
        "|---|---|---:|---:|---:|---:|---:|",
        *margins,
        "",
        "On the independent prompts subtract each sign control from its corresponding edit. The interval resamples twelve topics while keeping all four measurements of each topic together.",
        "",
        "| File | Missing | Supplied | Contrast | 95% interval |",
        "|---|---:|---:|---:|---|",
        *differences,
        "",
        "The actual calls use the original format and 24-token budget with no prefix provided. All counts below are for the 24 independent requests with a correct card and missing measurement.",
        "",
        "| File | Starts | Calls | Overlap | Invalid | Correct month | Solved |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *calls(panels["independent"], labels),
        "",
    ]
