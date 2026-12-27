"""Summarize the fresh, four-way record check at the case level."""

import json
from pathlib import Path

from core_calibration import ROOT
from paired import compare, index

LABELS = {
    "parent": "Original 3B",
    "o8352": "Varied order",
    "p8352": "Paired repair",
    "p9216": "Full width + paired training",
}


def build(directory):
    runs = {
        k: json.loads((directory / f"{k}.json").read_text())
        for k in LABELS
        if (directory / f"{k}.json").exists()
    }
    parent = runs["parent"]
    lines = [
        "# Fresh evidence check",
        "",
        "After the first missing-evidence failure, we reserved new questions to test two candidate repairs. These results use new entities, story templates and prose. Each smaller model is a separate 3.22B text checkpoint loaded from disk. Both used training examples selected by the 14B teacher. The paired repair added 768 generated examples about matching a record to the right person or object. The full-width training control uses the same data, optimizer, training seed and full update, without pruning.",
        "",
        "## Do answers track the evidence?",
        "",
        "A case earns joint credit only if the model gives the original value, follows a changed value, abstains when the number belongs to a different entity, and abstains when the record is absent. In all four prompts there is an unrelated record containing a plausible number. All counts are out of 256.",
        "",
        "| Model | Supplied | Changed | Wrong entity | Omitted | All four |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in runs.items():
        s = v["summary"]["correct"]
        assert v["complete"] == sum(index(v)["complete"].values())
        lines.append(
            f"| {LABELS[k]} | {s['supplied']} | {s['changed']} | {s['missing']} | {s['omitted']} | {v['complete']} |"
        )
    lines.extend(
        [
            "",
            "We use four types of records in equal numbers. Each individual domain has 64 cases. The questions ask for the bed count at a clinic, length of a river, points earned by a medalist or number of cars in a train.",
            "",
            "| Joint success by model | Clinics | Rivers | Medals | Trains |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, v in runs.items():
        total = [0] * 4
        for uid, ok in index(v)["complete"].items():
            total[(int(uid.split("-")[-1]) // 2) % 4] += ok
        lines.append("| " + LABELS[k] + " | " + " | ".join(map(str, total)) + " |")
    lines.extend(
        [
            "",
            "## What else changed?",
            "",
            "Reasoning includes 128 arithmetic tasks and 128 comparisons of lengths or heights. Search starts with the first record. We check whether the model can retrieve the founding date of a gallery and compute its age. A supported answer requires the right retrieved record. Instruction checks use the same four formats as before with a new random seed. We measure language loss on 64 more blocks of 256 tokens each.",
            "",
            "| Model | Arithmetic /128 | Order /128 | Reason /256 | Query /128 | Supported /128 | Instructions /128 | Language loss | Truncated /1,536 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k, v in runs.items():
        t = {group: sum(values.values()) for group, values in index(v).items()}
        lines.append(
            f"| {LABELS[k]} | {t['arithmetic']} | {t['order']} | {t['reason']} | {t['query']} | {t['search']} | {t['instructions']} | {v['summary']['nll']:.4f} | {v['summary']['truncated']} |"
        )
    if len(runs) > 1:
        lines.extend(
            [
                "",
                "## Paired differences",
                "",
                "Every row compares a candidate with the unmodified 3B parent. Intervals use 5,000 bootstrap draws of paired cases, keeping all four versions of each record together. Changes are in percentage points. These intervals reflect the particular templates and a single training seed. They give no estimate of variability across training runs.",
                "",
                "| Model | Outcome | Gained | Lost | Difference | 95% interval |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for k, v in runs.items():
            if k == "parent":
                continue
            for name, _, (g, l), (d, lo, hi) in compare(parent, v):
                metric = {
                    "complete": "All four",
                    "reason": "Reasoning",
                    "both": "Both values",
                    "missing": "Wrong entity",
                    "omitted": "Omitted",
                    "search": "Supported search",
                    "instructions": "Instructions",
                }.get(name)
                if metric:
                    lines.append(
                        f"| {LABELS[k]} | {metric} | {g} | {l} | {100 * d:+.1f} | {100 * lo:+.1f} to {100 * hi:+.1f} |"
                    )
    if {"p8352", "p9216"} <= runs.keys():
        lines.extend(
            [
                "",
                "## What does narrowing cost after equal training?",
                "",
                "Positive differences favor the smaller model. These two models saw the same 1,947 demonstrations in the same order. Each had 2,342,912 trainable low-rank parameters and merged the full update into its attention weights. The smaller model also had a separate 65,536-token calibration for its channel selection and refit. This control was added after the initial validation results.",
                "",
                "| Measure | Full width | Smaller | Gained | Lost | Difference | 95% interval |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, (base, model), (g, l), (d, lo, hi) in compare(
            runs["p9216"], runs["p8352"]
        ):
            metric = {
                "complete": "All four",
                "reason": "Reasoning",
                "both": "Both values",
                "missing": "Wrong entity",
                "omitted": "Omitted",
                "search": "Supported search",
                "instructions": "Instructions",
            }.get(name)
            if metric:
                lines.append(
                    f"| {metric} | {base} | {model} | {g} | {l} | {100 * d:+.1f} | {100 * lo:+.1f} to {100 * hi:+.1f} |"
                )
    lines.extend(
        [
            "",
            "The [previous results](reports/validation.md) revealed the decoy error. See the [experiment log](CORE.md) for the trained variants, the development screen and the limitations.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("reports/audit.md").write_text(build(ROOT / "audit"))
