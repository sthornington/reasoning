"""Aggregate crossed-factor counterfactuals and depth alignment without raw states."""

import dense_scale_factor_analysis as a
from dense_channel_report import table
from followups import row

START = "**Can the two scores still distinguish a simultaneous change of premise and instruction?**"


def name(site):
    if site == 52:
        return "final norm"
    return f"{site // 2} " + ("feed-forward" if site % 2 else "attention")


def report():
    if not a.READY.is_file():
        return []
    data = a.checked()
    scores, depth, main = [], [], []
    for panel, count in a.COUNTS.items():
        for m in a.MODELS:
            label = "padded" if m == a.REF else m
            doc = data[m][panel]
            scores.append(row(panel, label, count, *doc["score"]))
            for i, site in enumerate(doc["depth"]):

                def fmt(vals):
                    return [f"{v:.6f}" for v in vals]

                if i == 45:
                    main.extend(
                        row(panel, label, key, *fmt(vals))
                        for key, vals in zip(a.LABELS, site, strict=True)
                    )
                depth.append(
                    row(panel, label, name(i), *(v for vals in site for v in fmt(vals)))
                )
    return [
        START,
        "",
        "Each set crosses two premises with two instructions at one answer code. The training panel has three codes per problem. The two transfer panels have already informed this diagnostic. Each capture used 1,440 histories including 384 evidence histories excluded from these tables. Thirty repeats per capture and a full reload of the padded file had to match exactly.",
        "",
        "Use only the two offered symbols and express their score difference in the direction of yes. Split the four differences into their average, the two separate effects and their interaction. Positive counts sets with the correct sign of the interaction. Exact requires all four signs to be right, with ties counted as misses. Center removes the average. Each following column replaces just the named component with its value from the 2.98B padded student. All restores all four. Each manipulation uses related questions and earns no credit for independent generation.",
        "",
        *table(
            "Panel/File/Sets/Positive/Exact/Center/Mean/Premise/Instruction/Product/All",
            scores,
            2,
        ),
        "After the feed-forward branch at layer 22, the last layer with a width change. Error is squared distance divided by the reference squared norm. Cosine measures alignment and Scale is the ratio of norms. Each comparison pools all sets and channels for one component of the last prompt position. A shared final three layers still have access to different histories.",
        "",
        *table("Panel/File/Component/Error/Cosine/Scale", main, 3),
        "Every recorded position in depth order. Each triplet gives the same three measurements for the indicated component. These summaries describe changes in the residual stream. Causal effects require interventions.",
        "",
        *table(
            "Panel/File/Site/"
            + "/".join(
                k.title() + " " + v
                for k in a.LABELS
                for v in ("error", "cosine", "scale")
            ),
            depth,
            3,
        ),
    ]
