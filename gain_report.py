"""Compressed, verified summaries of the internal scale interventions."""

import norm_transfer as n
from followups import row
from width_study import read


def report():
    rows, controls = [], []
    original = None
    changes = []
    for arm, files in n.GROUPS.items():
        if not n.marker(arm).exists():
            continue
        data = read(n.marker(arm))["data"]
        if original is None:
            original = data["base"]
        elif arm not in n.PARENTS and original != data["base"]:
            raise ValueError("Different starting responses")
        agreement = data["tokens"] if data["agreement"] is None else data["agreement"]
        if arm in n.ORDERED:
            rows.append(
                row(
                    n.b.ALL[n.PARENTS[arm]],
                    0,
                    0,
                    *(
                        q[f]
                        for q in data["base"].values()
                        for f in ("joint", "exact", "sets")
                    ),
                    "–",
                    "–",
                )
            )
        if arm == n.CALLS:
            changes = disagreements(data["disagreements"])
        if arm in n.REPLAY:
            target = next(a for a in n.ORDERED if n.PARENTS[a] == n.PARENTS[arm])
            if (
                n.marker(target).exists()
                and data["base"] != read(n.marker(target))["data"]["base"]
            ):
                raise ValueError("Different transfer starting point")
        else:
            controls.append(
                row(
                    n.FILES[arm],
                    f"{agreement} / {data['tokens']}",
                    *(f"{sum(data['loss'][i : i + 24]) / 24:.4f}" for i in (0, 24, 48)),
                )
            )
        for k, name in files.items():
            meta = n.checked(k)
            d = data["files"][k]
            scores = d["physical"]
            cmp = d["match"]
            rows.append(
                row(
                    name,
                    meta["vectors"],
                    f"{meta['changed']:,}",
                    *(
                        q[field]
                        for q in scores.values()
                        for field in ("joint", "exact", "sets")
                    ),
                    f"{cmp['maximum']:.5f}",
                    cmp["different"],
                )
            )
    if not rows:
        return []
    return [
        "## Can changing normalization gains recover several skills together?",
        "",
        "Start from the unedited 2.69B joint reduction. Use 288 teacher rule answers and 190 decisions from 95 complete teacher tool sessions. The [scale study](ACTIVATIONS.md#can-changing-activation-scales-repair-several-skills-together) keeps every other weight and the exact file length fixed. The parent control uses the uncut model's preferred token at the same teacher prefixes. Agreement counts training labels shared with the teacher. The three columns are mean training losses against each run's own labels. The [ordering comparison](ACTIVATIONS.md#does-channel-order-change-what-can-be-repaired) repeats the identical 120B fit from two other joint reductions. Each starts from its own arrangement of the channels. Transferred scales have no training pass on the receiving model.",
        "",
        "| Supervision | Agreement | Pass 1 | Pass 2 | Pass 3 |",
        "|---|---:|---:|---:|---:|",
        *controls,
        "",
        *changes,
        "The first panel and second panel each have twelve lookup comparisons and 36 rule answers in six sets. Each checks the first token only. Attention and feed-forward rows apply parts of the same teacher fit. The control fits both sets of gains. The last two columns compare scaling activations with reloading the actual vectors, over 120 first-token distributions. Gap is the maximum absolute logit difference. Changes count top-token disagreements. Both rollbacks must recover the starting logits.",
        "",
        "| File | Vectors | Gains changed | Lookup A | Rules A | Sets A | Lookup B | Rules B | Sets B | Gap | Changes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        row(
            "Joint reduction",
            0,
            0,
            *(q[f] for q in original.values() for f in ("joint", "exact", "sets")),
            "–",
            "–",
        ),
        *rows,
        "",
    ]


def disagreements(counts):
    total = sum(counts.values())
    return [
        "The [crossed supervision test](ACTIVATIONS.md#which-teacher-decisions-improve-the-compact-model) uses 120B labels for either complete tool calls or complete answers. It uses the uncut student for the remaining labels. Both models see the same sequence up to each predicted token. The counts below include command arguments and termination.",
        "",
        "| Different labels | Card | Web | Grounded answer | Rule |",
        "|---:|---:|---:|---:|---:|",
        row(total, counts["card"], counts["web"], counts["answer"], counts["rules"]),
        "",
    ]
