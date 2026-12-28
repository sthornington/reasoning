"""Aggregate the matched training and offline MCP replays, keeping replies private."""

from statistics import mean

import layer_reserve as reserve
import state_fit as fit
import state_tools as tools
from followups import row


def prefix_diagnostic(data):
    rows = data["rows"]
    questions = fit.live.fresh()
    prefix = "Response: "
    adjusted = {
        q.uid: r["done"]
        and r["pred"].removeprefix(prefix).strip().casefold() == q.answer.casefold()
        for q, r in zip(questions, rows, strict=True)
    }
    original = fit.live.scores(data, questions)
    return [
        sum(r["pred"].startswith(prefix) for r in rows),
        sum(original.values()),
        sum(adjusted.values()),
        sum(fit.live.paired_questions(questions, original)[0].values()),
        sum(fit.live.paired_questions(questions, adjusted)[0].values()),
    ]


def report():
    records = {k: fit.checked(k) for k in fit.ARMS if fit.marker(k).exists()}
    lines = []
    if records:
        parent = next(iter(records.values()))
        if any(
            any(d[key] != parent[key] for key in ("before", "bytes", "batches"))
            for d in records.values()
        ):
            raise ValueError("Mismatched base, encoded exercises or adapter size")
        lines += [
            "## Can short calculations help after the first cut?",
            "",
            "We [trained new adapters](ACTIVATIONS.md#can-short-calculations-repair-deliberation) on 512 exercises and 320 decisions from checked 120B runs. Both versions learn to close the work field and give a final answer. Worked steps also learns a short synthetic calculation. The [free generation and game results](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) use a different set and wording.",
            "",
            f"Each adapter adds {fit.n.b.f.N * fit.d.RANK * (fit.n.b.WIDTH + fit.n.b.f.HIDDEN):,} parameters and {parent['bytes']:,} bytes to the same packed model. All 26 feed-forward down projections receive rank-eight updates. The two training objectives see different numbers of tokens.",
            "",
            "The following checks supply the common prefix before the first differing token of the calculation or of the final answer after immediate closure. Both requires that the next token rank first for both questions. Margin is the mean difference between logits for the correct token and its paired alternative. A model can favor one alternative while predicting neither. Difficulty four and six each use 16 new pairs with the training wording.",
            "",
            "| File | Difficulty | Calculation both /16 | Margin | Answer both /16 | Margin |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for label, parts in [("Cut", parent["before"])] + [
            (fit.ARMS[k], v["active"]) for k, v in records.items()
        ]:
            for lvl, (cal, ans) in zip((4, 6), parts, strict=True):
                lines.append(
                    row(
                        label,
                        lvl,
                        cal["both"],
                        f"{mean(cal['margin']):+.2f}",
                        ans["both"],
                        f"{mean(ans['margin']):+.2f}",
                    )
                )
        lines += [
            "",
            "### How often did the output prefix spoil exact answers?",
            "",
            "We accidentally taught the prefixed models to emit the literal text `Response:` after the closing token. The parser treats this as part of the answer. Cleaned removes that exact leading label and a space once, after generation. Strict is the official result. The corrected fits use a single closing token. No game actions or tool decisions are rescored.",
            "",
            "| File | Prefixed /224 | Strict /224 | Cleaned /224 | Strict pairs /112 | Cleaned pairs /112 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k in ("teacher", reserve.t.INTACT, reserve.t.BASE, *reserve.STATES):
            if reserve.marker(k).exists():
                reserve.checked(k)
                lines.append(
                    row(
                        reserve.FILES[k],
                        *prefix_diagnostic(reserve.read(reserve.marker(k))),
                    )
                )
        lines.append("")
    for mode, limit in tools.MODE.items():
        if not tools.marker(tools.BASE, mode).exists():
            continue
        teacher, _ = tools.checked("teacher", mode)
        control, _ = tools.checked(tools.BASE, mode)
        lines += [
            f"## Did calculation training preserve tool decisions at {limit} tokens?",
            "",
            "Each run uses the same changed catalog and archived observations through MCP. Complete requires the correct decision and citations using precisely the required calls. Both counts complete decisions in both directions. Reading supplies the evidence. Lost counts earlier complete decisions that failed. The teacher scores come from the original catalog comparison. Here we reload the student controls and run the catalog alone. Seconds include model calls only.",
            "",
            "| File | First /72 | Complete /72 | Both /36 | Reading /24 | Teacher lost | Cut lost | GPU MiB | Seconds |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, name in {"teacher": "120B teacher", **tools.FILES}.items():
            if k != "teacher" and not tools.marker(k, mode).exists():
                continue
            val, cost = tools.checked(k, mode)
            lines.append(
                row(
                    name,
                    val["first"],
                    len(val["tools"]),
                    len(val["pairs"]),
                    val["read"],
                    len(teacher["tools"] - val["tools"]),
                    len(control["tools"] - val["tools"]),
                    f"{sum(cost['buffers'].values()):,.2f}" if cost else "–",
                    f"{cost['seconds']:.2f}" if cost else "–",
                )
            )
        lines.append("")
    return lines
