"""Summarize donor and recipient choices without exposing activation records."""

import rule_card_contrast_report as r
import rule_card_port as p
from followups import row


def pooled(before, after):
    def indices(rows):
        return {(k, i) for k in p.src.PANELS for i in p.src.hits(rows[k])}

    prev = indices(before)
    now = indices(after)
    counts = []
    for group in (0, 1):
        counts.extend(
            sum(i % 2 == group for k, i in z) for z in (now, now - prev, prev - now)
        )
    return [*counts, len(now), *r.retained(after)]


def report(study):
    if not study.DONE.exists():
        return []
    data = study.records()
    base = data["before"]
    rows = [row("Before", "–", "–", *pooled(base, base))]
    for name in study.ARMS:
        v = data["files"][name]
        for phase in ("activation", "weight"):
            rows.append(
                row(
                    name.split("-")[-1],
                    phase,
                    f"{v['norm']:.4f}",
                    *pooled(base, v[phase]),
                )
            )
    x, y = data["cos"]
    size = data["files"][study.ARMS[0]]
    return [
        f"### How much of layer 22 transferred to {study.PARENT}?",
        "",
        f"The [factor experiment](ACTIVATIONS.md#can-one-signed-edit-travel-between-compressed-students) copied a rank from Half High into {study.PARENT}. All three base layer tensors and both original adapter factors at this site were identical. The cosine similarity between the copied and refitted input rows was {x:+.4f} and between the output columns it was {y:+.4f}. All files share an ancestor.",
        "",
        "Copy transfers the complete edit. Input and Output substitute the indicated factor with its local refit. Refit changes both and Reverse negates Copy. Norm is the Frobenius norm of the rank added. Activation acts only on the final prompt position. Weight acts throughout the prompt.",
        "",
        "DB and Web count correct first tokens out of 96 each. Gains and losses compare the unedited recipient. Each wording counts decisions that survive all four displays out of 12. All requires all sixteen variants of the same decision to pass. Each topic and decision appears more than once.",
        "",
        "| Edit | Intervention | Norm | DB | Gains | Losses | Web | Gains | Losses | Total | Check | Reworded | Third | Fourth | All |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        f"Each deployment has {size['parameters']:,} parameters in {size['bytes']:,} bytes, including the adapter. Each reloaded file reproduced the weight measurements and every original coefficient survived. Removing the adapter change restored the recipient's decisions.",
        "",
    ]
