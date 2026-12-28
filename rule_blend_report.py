"""Public aggregates only for fixed response fitting and reciprocal swaps."""

import rule_blend as b
from followups import row

LABELS = {"base": "Recipient", **{k: b.r.MATCH[k] for k in b.DONORS}, **b.r.BLEND}


def ratios(layers, k):
    return [
        sum(v[domain][k] for v in layers) / sum(v[domain]["distance"] for v in layers)
        for domain in ("tools", "rules")
    ]


def metrics(v):
    web = v["web"]["start"]
    args = v["argument"]
    cases = b.r.validate_cases()["replication"]
    margins = list(zip(cases, v["rules"], strict=True))
    return [
        sum(web[::2]),
        sum(web[1::2]),
        sum(args["space"][::2]),
        sum(not x for x in args["start"][1::2]),
        *(
            sum(x > 0 for q, x in margins if q.domain == domain)
            for domain in b.r.DOMAINS
        ),
    ]


def tables(data):
    fits, probes = [], []
    for k, label in LABELS.items():
        probes.append(row(label, "None", *metrics(data["readouts"][k])))
        if k in data["files"]:
            meta = data["files"][k]
            fits.append(
                row(
                    label,
                    meta["rank"],
                    f"{meta['adapter_parameters']:,}",
                    f"{meta['bytes']:,}",
                    *(f"{v:.4f}" for v in ratios(data["layers"], k)),
                )
            )
        for layer, values in data["swaps"].get(k, {}).items():
            probes.append(row(label, layer, *metrics(values)))
    return fits, probes


def report():
    if not b.DONE.exists():
        return []
    fits, probes = tables(b.checked())
    return [
        "### Can a fixed adapter reproduce two different responses?",
        "",
        "We [fit one adapter](ACTIVATIONS.md#can-a-single-fixed-update-preserve-both-responses) to reproduce the whole-command projection on tool examples and the sign control on puzzles. The mean uses their average on every training example. The reversed fit swaps the two targets. The model receives no task label during inference. Each file attaches to the same 2.69B model. Costs cover the adapter alone.",
        "",
        "The last two columns measure error on the independent catalog and on replication puzzles. For every layer we use the same unedited inputs. We sum squared differences from the intended response across positions and layers and divide by the squared difference between the two original updates on those inputs. Zero is an exact match. An exact arithmetic mean would score 0.25. Both mean controls also have a rank limit.",
        "",
        "| File | Rank | Parameters | Bytes | Tool error | Puzzle error |",
        "|---|---:|---:|---:|---:|---:|",
        *fits,
        "",
        "The following probes run all four layers together. A layer number means we replaced just that layer with its counterpart from the opposite rank-seven assignment. We verified exact replay after reload and rollback. The first two counts measure predicted search starts with missing and supplied evidence. We then supply the verb or the whole command and count correct separators and stops. The puzzle columns compare two candidate tokens at their first difference.",
        "",
        "| File | Layer exchanged | Missing /24 | Supplied /24 | Space /24 | Stop /24 | Logic /48 | Letters /48 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *probes,
        "",
        "These diagnostics reuse development panels. The [tool and game comparisons](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) measure independent performance as deployments finish.",
        "",
    ]
