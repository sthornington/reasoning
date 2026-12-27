"""Publish aggregate held-out outcomes and uncertainty, never prompts or weights."""

import json
import re
from pathlib import Path

from core_calibration import ROOT
from core_eval import problems
from paired import compare, index
from tasks import normalize

LABELS = {
    "parent": "Original 3B",
    "random": "Random cut",
    "fisher": "Fisher cut",
    "selected": "Fisher + transfer",
    "augmented": "Fisher + varied order",
    "paired": "Paired repair (exploratory)",
    "matched": "Full width + paired training",
    "dense": "Original 14B",
}


def build(directory):
    runs = {
        k: json.loads((directory / f"{k}.json").read_text())
        for k in LABELS
        if (directory / f"{k}.json").exists()
    }
    reference = runs["parent"]
    lines = [
        "# Held-out results",
        "",
        "We test how a model answers a new question, updates its answer when the record changes, and handles a missing fact. Each run starts in a fresh process. No teacher, editor or training adapter participates in generation. The paired repair and its full-width control were designed after inspecting earlier errors on this split. Read their results as exploratory.",
        "",
        "## Short answers",
        "",
        "The reasoning score counts 128 two-step inventory calculations and 128 questions about relative positions. The templates, entities and wording differ from development. The operation types overlap training. A case counts as correct only with a completed response. Other than the separate instruction check, answers use the same case, article and punctuation normalization as the pilot.",
        "",
        "| Model | Text parameters | Arithmetic /128 | Order /128 | Total /256 | Instructions /128 | Recall /256 | Language loss | Truncated /1,792 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in runs.items():
        s = v["summary"]
        t = {kind: sum(group.values()) for kind, group in index(v).items()}
        lines.append(
            f"| {LABELS[k]} | {s['parameters']:,} | {t['arithmetic']} | {t['order']} | {t['reason']} | {t['instructions']} | {t['recall']} | {s['nll']:.4f} | {s['truncated']} |"
        )
    lines.extend(
        [
            "",
            "Instructions use exact case and formatting across four short transformations. Recall uses first-hop questions from MuSiQue and may undercount aliases. Passage loss in nats per predicted token covers 64 reserved blocks of 256 tokens. Truncations cover the seven main prompt types, excluding the separate instruction check.",
            "",
            "## What the model does with evidence",
            "",
            "Each figure is out of 256. We count both versions only when the original and the changed value are correct on the same case. In the missing version an irrelevant record still contains a plausible number. Correct abstention requires UNKNOWN.",
            "",
            "| Model | Original | Changed | Both | Abstained | Retrieved | Supported answer |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k, v in runs.items():
        t = v["summary"]["correct"]
        lines.append(
            f"| {LABELS[k]} | {t['supplied']} | {t['changed']} | {t['both']} | {t['missing']} | {t['query']} | {t['search']} |"
        )
    lines.extend(
        [
            "",
            "The search task supplies the first record about a race. The model writes a query for the next record, a local SQLite full-text index returns up to two hits and the model computes an elapsed time. Credit requires the true supporting record among the hits. This tests a guided second lookup. It does not test the decision to initiate a search.",
            "",
            "## Paired changes from the 3B parent",
            "",
            "Gains and losses count individual cases. The difference and interval use percentage points, with 5,000 bootstrap resamples of paired cases per outcome. The intervals reflect variation among these questions, conditional on the fitted weights and templates. They cannot measure variation across training seeds or novel task families. At a perfect score they may collapse to zero.",
            "",
            "| Model | Measure | Gained | Lost | Difference | 95% interval |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for k, v in runs.items():
        if k == "parent":
            continue
        if v["language_digest"] != reference["language_digest"]:
            raise ValueError("Different token sequences")
        for kind, _, (gain, lost), (delta, lo, hi) in compare(reference, v):
            metric = {
                "reason": "Reasoning",
                "both": "Both records",
                "missing": "Abstention",
                "search": "Supported search",
                "instructions": "Instructions",
                "recall": "Recall",
            }.get(kind)
            if metric:
                lines.append(
                    f"| {LABELS[k]} | {metric} | {gain} | {lost} | {100 * delta:+.1f} | {100 * lo:+.1f} to {100 * hi:+.1f} |"
                )
    if len(runs) == 1:
        lines = lines[: lines.index("## Paired changes from the 3B parent")]
    items = problems("test", 256)[0]
    by_key = {(r.kind, r.uid): r for r in items}
    first = {}
    for r in items:
        if r.kind == "reason":
            first.setdefault(r.prompt, r.uid)
    lines.extend(
        [
            "",
            "## Sensitivity to repeated questions",
            "",
            f"The first split has {len(first)} distinct reasoning prompts among 256. Primary scores and bootstrap intervals use all generated cases, so a repeated prompt can receive extra weight. Counting only the first occurrence of each yields the results below. There were no exact prompt overlaps with training.",
            "",
            f"| Model | Correct /{len(first)} |",
            "|---|---:|",
        ]
    )
    for k, v in runs.items():
        results = index(v)["reason"]
        unique = sum(results[uid] for uid in first.values())
        lines.append(f"| {LABELS[k]} | {unique} |")
    lines.extend(
        [
            "",
            "## Does answer format explain the result?",
            "",
            "These additional checks were chosen after inspecting the original and the Fisher cut. Strict scoring above remains the primary result. On the flag questions the model must give just a color. The second check accepts the right first normalized word even if more text follows. Choosing randomly among the four colors in each prompt would average 32 correct. A decoy error means the model returned exactly the number attached to an unrelated ship in the missing-evidence problem.",
            "",
            "| Model | Strict order /128 | First word /128 | Copied decoy /256 | Other missing-record errors /256 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, v in runs.items():
        loose = 0
        copied = 0
        for r in v["rows"]:
            if r["kind"] == "reason" and int(r["uid"].split("-")[-1]) % 2:
                item = by_key[r["kind"], r["uid"]]
                loose += normalize(r["answer"]).split()[:1] == [item.target]
            if r["kind"] == "missing":
                item = by_key[r["kind"], r["uid"]]
                (decoy,) = re.findall(r"berth ([0-9]+)", item.prompt)
                copied += normalize(r["answer"]) == decoy
        order = sum(index(v)["order"].values())
        remaining = 256 - v["summary"]["correct"]["missing"] - copied
        lines.append(f"| {LABELS[k]} | {order} | {loose} | {copied} | {remaining} |")
    lines.extend(
        [
            "",
            "The [distillation log](CORE.md) describes the development choices and limitations. The [Theta trials](THETA.md) concern an independent 8B model.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("reports/validation.md").write_text(build(ROOT / "validation"))
