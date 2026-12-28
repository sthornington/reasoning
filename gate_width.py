"""Replay the same activation swaps before and after narrowing and distillation."""

import argparse

import state_gate as h
import state_native as n
from inquiry import write
from skills_probe import digest
from width_study import read

b, s = n.b, h.s
ROOT = h.ROOT / "width"
WIDE = {h.PARENT: "Layer 0 parent", s.n.SOURCE: "Cut", **s.NATIVE}
SMALL = {k: b.FILES[k] for k in (b.BASE, "map-pair")} | n.FILES
ARMS = {"wide": WIDE, "small": SMALL}
FIXED = {"locked": [17, 20, 23, 24], "adjacent": [16, 19, 22, 25]}


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected deployment")
    return ROOT / (arm + ".json")


def config(arm):
    marker(arm)
    ref = h.checked()
    if FIXED["locked"] != ref["sites"]["strong"]:
        raise ValueError("Discovery sites changed")
    if arm == "wide":
        model = h.config()["base"]
        edits = {h.PARENT: h.config()["source"]}
        edits.update({k: s.checked(k)["sha256"] for k in s.NATIVE})
    else:
        model = b.config()["narrow"]
        edits = {"map-pair": b.checked()["edits"]["map-pair"]["sha256"]}
        edits.update({k: n.checked(k)["sha256"] for k in n.FILES})
    return {
        "version": 1,
        "model": model,
        "edits": edits,
        "reference": digest(ref),
        "prompts": h.config()["panels"],
        "sites": FIXED,
    }


def validate(arm, data):
    if set(data) != set(ARMS[arm]):
        raise ValueError("Incomplete sweep")
    for entry in data.values():
        h.validate(entry, FIXED)
    if arm == "wide":
        # Require bitwise reproduction of the original selection and all panels.
        v = data[h.PARENT]
        original = {
            "single": v["single"],
            "sites": {k: x for k, x in v["sites"].items() if k not in FIXED},
            "panels": {
                panel: {k: x for k, x in values.items() if k not in FIXED}
                for panel, values in v["panels"].items()
            },
        }
        if original != h.checked():
            raise ValueError("Original activation map changed")
    for v in data.values():
        for rec in v["panels"].values():
            if (
                v["sites"]["strong"] == FIXED["locked"]
                and rec["locked"] != rec["strong"]
            ):
                raise ValueError("Repeated intervention disagrees")


def checked(arm):
    doc = read(marker(arm))
    if config(arm) != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Activation replay changed")
    validate(arm, doc["data"])
    return doc["data"]


def evaluate(arm, cfg, probe):
    """Run the same measurement with each set of verified weights."""
    import torch

    data = {}
    wide = arm == "wide"
    deployment = s.card_focus.deployed(s.n.SOURCE) if wide else b.narrow(b.config())
    with torch.no_grad(), deployment as (engine, g):
        for k in ARMS[arm]:
            print("Mapping", k, flush=True)
            params = None
            if k in cfg["edits"]:
                file = (
                    h.sites.path(k)
                    if k == h.PARENT
                    else s.path(k)
                    if wide
                    else n.path(k)
                    if k in n.FILES
                    else b.path(k)
                )
                width = s.n.b.WIDTH if wide else b.fold.WIDTH
                params = b.load_adapter(g, file, cfg["edits"][k], width)
            data[k] = probe(engine, params)
    return data


def run(arm):
    cfg = config(arm)
    data = evaluate(arm, cfg, lambda engine, params: h.scan(engine, params, FIXED))
    validate(arm, data)
    if config(arm) != cfg:
        raise ValueError("Inputs changed during replay")
    write(marker(arm), {"config": cfg, "data": data, "digest": digest(data)})


def jobs():
    from campaign import Work

    for arm in ARMS:
        deps = (h.DONE,)
        if arm == "small":
            deps += (b.DONE, *(n.marker(k) for k in n.FILES))
        yield Work(
            "gate-width-" + arm,
            marker(arm),
            ("./torch-run", "gate_width.py", arm),
            deps,
        )


def drops(panel, name):
    return h.delta(panel["base"], panel[name])


def contrast(panel):
    """Count exhibit pairs where the locked swap weakens the signal more."""
    from statistics import mean

    locked, nearby = (drops(panel, key) for key in FIXED)
    diff = [a - b for a, b in zip(locked, nearby, strict=True)]
    return [
        f"{mean(panel['base']['margins']):+.3f}",
        panel["base"]["groups"],
        f"{mean(locked):+.3f}",
        sum(x > 0 for x in locked),
        f"{mean(nearby):+.3f}",
        sum(x > 0 for x in diff),
        *(f"{mean(drops(panel, key)):+.3f}" for key in ("random", "quiet", "strong")),
    ]


def substitution(entry):
    # A joint exchange is not a sum of single-layer effects. Compare only
    # interventions that differ by replacing 23 with 19 in the same trio.
    sites = entry["sites"]
    if sites["strong"] != [17, 19, 20, 24] or sites["locked"] != FIXED["locked"]:
        return None
    from statistics import mean

    cells = []
    for name in h.PANELS[1:]:
        panel = entry["panels"][name]
        diffs = h.delta(panel["locked"], panel["strong"])
        cells += [f"{mean(diffs):+.3f}", sum(d > 0 for d in diffs)]
    return cells


def report():
    from followups import row

    data = {arm: checked(arm) for arm in ARMS if marker(arm).exists()}
    if not data:
        return []
    lines = [
        "## Do the same layers still matter at 1.71B?",
        "",
        "We [locked four sites before testing the other files](ACTIVATIONS.md#do-the-same-four-layers-carry-the-distinction-after-narrowing). The original four are layers 17, 20, 23 and 24. The neighboring control uses layers 16, 19, 22 and 25. The random control uses 3, 6, 9 and 25. Each file also gets a new selection based only on its own 26 individual swaps in the original catalog. Counts below give the number of original sites in that selection. The 2.69B files use 6,144 channels per down projection and the 1.71B files use 2,048.",
        "",
        "| Student | File | Selected four | Overlap /4 | Quiet four |",
        "|---|---|---|---:|---|",
    ]
    for arm, files in data.items():
        for k, record in files.items():
            sites = record["sites"]
            lines.append(
                row(
                    "2.69B" if arm == "wide" else "1.71B",
                    ARMS[arm][k],
                    ", ".join(map(str, sites["strong"])),
                    len(set(sites["locked"]) & set(sites["strong"])),
                    ", ".join(map(str, sites["quiet"])),
                )
            )
    lines += [
        "",
        "Each row covers six pairs of exhibits. Margin measures how strongly the model distinguishes matching from mismatched cards on average. Solved requires the correct first token in all four cases in a pair. Each intervention column gives the drop in margin after a swap. Positive counts pairs in which the locked sites reduced the distinction. Larger counts pairs where that drop exceeded the neighboring control. The two fresh orders share all six pairs. None of these measures requires a completed tool call.",
        "",
        "| File | Panel | Margin | Solved /6 | Locked | Positive /6 | Neighbor | Larger /6 | Random | Quiet | Reselected |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, files in data.items():
        for k, record in files.items():
            for name in h.PANELS[1:]:
                lines.append(row(ARMS[arm][k], name, *contrast(record["panels"][name])))
    contrasts = [
        row(ARMS[arm][k], *cells)
        for arm, files in data.items()
        for k, record in files.items()
        if (cells := substitution(record)) is not None
    ]
    if contrasts:
        lines += [
            "",
            "### What happens when the swap includes layer 19 instead of 23?",
            "",
            "Exploratory comparison for files where the two four-layer sets differed only at these sites. Both swaps include 17, 20 and 24. A positive number means exchanging layer 19 with those three weakened the distinction more than exchanging layer 23 with them. Counts are paired within each panel. This does not isolate either layer alone. The two fresh orders use the same six pairs and all narrow deployments share the same base.",
            "",
            "| File | Changed | Positive /6 | Fresh first | Positive /6 | Fresh last | Positive /6 |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *contrasts,
        ]
    return [*lines, ""]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    run(parser.parse_args().arm)
