"""Report adapter subspaces, paired decisions and independently checked behavior."""

from statistics import fmean

import rule_pair_spaces as study
from followups import row


def totals(rows):
    missing, full, ask, verdict, early, repeat = zip(*rows, strict=True)
    return [
        sum(ask),
        sum(verdict),
        sum(a and b for a, b in zip(ask, verdict, strict=True)),
        sum(early),
        sum(repeat),
        f"{fmean(missing):+.4f}",
        f"{fmean(full):+.4f}",
        f"{fmean(missing) - fmean(full):+.4f}",
    ]


def report():
    if not study.DONE.exists():
        return []
    data = study.records()
    base = data["files"][study.ARMS[0]]
    geometry = data["geometry"]
    layers = [
        row(k, *(f"{100 * x:.3f}" for x in values))
        for k, values in [
            *zip(study.p.anchor.SITES, geometry, strict=True),
            ("Mean", list(map(fmean, zip(*geometry, strict=True)))),
        ]
    ]
    results = [
        row(split, route, name, *totals(data["probe"][name][split][route]))
        for split in study.PANELS
        for route in study.ROUTES
        for name in (*study.FILES, *study.POSITIONS)
    ]
    return [
        "### Where did the change in the refitted adapter go?",
        "",
        f"All four [subspace edits](ACTIVATIONS.md#did-the-refit-change-what-the-adapter-reads-or-what-it-writes) use {base['parameters']:,} parameters and {base['bytes']:,} bytes. Input keeps the original input space. Output keeps the original output space. Both keeps the two spaces. Flip reflects the new input component. Each adapter reproduced its first-token interventions after export and rollback passed.",
        "",
        "The first four numbers in each row partition the squared distance of High from Path before rounding, as percentages. The remaining columns measure each export's distance from Path as a percentage of the original change, using ordinary Frobenius distance after rounding. Means weight the layers equally.",
        "",
        "| Layer | Old spaces | New input only | New output only | Both new | Input | Output | Both | Flip |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *layers,
        "",
        "Each row covers 12 pairs. Ask and verdict count the required first tokens on incomplete and complete displays. Both requires the two successes on the same pair. Early means a premature yes or no. Extra means a tool call on complete evidence. Margins compare the required tool with the same supported verdict token under both conditions. Contrast is missing minus complete. Reworded uses the same keys as Check.",
        "",
        "Earlier and Last switch from Input to High only on earlier positions or on the last prompt token. Exchange substitutes the other prompt's change there. These three are diagnostic interventions. The file comparisons below use independent generation.",
        "",
        "| Split | Tool needed | Edit | Ask | Verdict | Both | Early | Extra | Missing | Complete | Contrast |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
    ]
