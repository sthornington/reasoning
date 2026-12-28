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
        available = {
            k: tools.checked(k, mode)
            for k in tools.ALL
            if tools.marker(k, mode).exists()
        }
        lines += [
            f"## Did calculation training preserve tool decisions at {limit} tokens?",
            "",
            "Each run uses the same changed catalog and archived observations through MCP. Complete requires the correct decision and citations using precisely the required calls. Both counts complete decisions in both directions. Reading supplies the evidence. Base losses use the unadapted 1.71B model for its own family and the 2.69B cut elsewhere. The teacher scores come from the original catalog comparison. Here we reload the student controls and run the catalog alone. Seconds include model calls only.",
            "",
            "| File | First /72 | Complete /72 | Both /36 | Reading /24 | Teacher lost | Base lost | GPU MiB | Seconds |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, name in {"teacher": "120B teacher", **tools.ALL}.items():
            if k != "teacher" and k not in available:
                continue
            val, cost = (teacher, None) if k == "teacher" else available[k]
            key = tools.bridge.BASE if k in tools.bridge.FILES else tools.BASE
            control = available[key][0]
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
    lines += overlap()
    return lines


def overlap():
    import state_transfer as fresh

    sides = ("state-steps", "state-answers")
    if not all(fresh.marker(k).exists() for k in sides):
        return []
    arms = [fresh.checked(k)[0] for k in sides]
    lines = [
        "## Which decisions did the two training methods share?",
        "",
        "Each row counts successes on exactly the same questions. The arms have equal rank, optimizer updates and exercise counts. Worked steps sees more training tokens. The fresh change and stability pairs reuse the same questions.",
        "",
        "| Test | Worked steps alone | Both | Answer training alone | Neither |",
        "|---|---:|---:|---:|---:|",
    ]

    def compare(label, count, a, b):
        lines.append(row(label, len(a - b), len(a & b), len(b - a), count - len(a | b)))

    compare("Reasoning pairs", 112, *(reserve.checked(k)[0] for k in sides))
    for key, label, count in [
        ("hits", "Fresh replies", 128),
        ("flip", "Fresh change pairs", 64),
        ("stable", "Fresh stable pairs", 64),
        ("all", "Fresh groups", 32),
    ]:
        compare(label, count, *(a[key] for a in arms))
    for mode, limit in tools.MODE.items():
        if all(tools.marker(k, mode).exists() for k in fit.NATIVE):
            out = [tools.checked(k, mode)[0] for k in fit.NATIVE]
            compare(f"Tools, {limit} tokens", 72, *(a["tools"] for a in out))
            compare(f"Tool pairs, {limit} tokens", 36, *(a["pairs"] for a in out))
    return [*lines, ""]


def margin_interval(a, b, index):
    """Keep both sides of each pair together, stratified by domain and level."""
    import random

    rng = random.Random(271704)
    values = [
        x - y
        for part, control in zip(a, b, strict=True)
        for x, y in zip(part[index]["margin"], control[index]["margin"], strict=True)
    ]
    if len(values) != 32:
        raise ValueError("Incomplete diagnostic")
    samples = sorted(
        sum(values[4 * j + rng.randrange(4)] for j in range(8) for _ in range(4)) / 32
        for _ in range(1000)
    )
    return mean(values), samples[24], samples[974]


def transport():
    import state_bridge as b

    if not b.DONE.exists():
        return []
    data = b.checked()
    cfg = b.config()
    names = {
        b.BASE: b.FILES[b.BASE],
        "injected": "Donor at decision",
        "exchanged": "Exchanged donor",
        **b.EDITS,
    }
    scores = data["scores"]
    lines = [
        "## Can an adapter move to a narrower model?",
        "",
        f"The [transport test](ACTIVATIONS.md#can-the-correction-travel-from-269b-to-171b) uses a recipient with {cfg['parameters']:,} parameters in {cfg['bytes']:,} bytes. Donor at decision supplies just the correction from the wider model at the last position in each layer. Exchanged donor supplies its counterpart from the other question. The three fitted files run without a donor and apply the new weights at every position. Compare the [free reasoning and game runs](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) separately.",
        "",
        "Both requires getting the first differing token right for both questions. Calculation supplies the common prefix of the steps and Answer uses the direct template. We combine the two difficulty levels. Margin is the average logit difference against the paired alternative. Error reductions compare the fitted and donor corrections on held-out recipient inputs, with one vote per layer. Difference compares the changes across paired prompts. A negative value means more squared error than predicting zero.",
        "",
        "| Treatment | Calculation both /32 | Margin | Answer both /32 | Margin | Output error reduction | Difference error reduction | Extra parameters | Extra bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, label in names.items():
        cells = []
        for j in (0, 1):
            parts = [v[j] for v in scores[k]]
            cells.extend(
                [
                    sum(v["both"] for v in parts),
                    f"{mean(x for v in parts for x in v['margin']):+.2f}",
                ]
            )
        if k in b.EDITS:
            v = data["edits"][k]
            cells.extend([f"{mean(x[j] for x in v['quality']):.1%}" for j in (0, 1)])
            cells.extend(
                [
                    f"{fit.n.b.f.N * fit.d.RANK * (b.fold.WIDTH + fit.d.HIDDEN):,}",
                    f"{v['bytes']:,}",
                ]
            )
        else:
            cells += ["–"] * 4
        lines.append(row(label, *cells))
    lines += [
        "",
        "We also compare the signed margins on the same questions. Each value is the first treatment minus the second with a descriptive 95% interval from 1,000 paired bootstrap samples within domain and difficulty. Each of those eight strata has only four pairs. The intervals describe variation across these questions, with one training seed.",
        "",
        "| Comparison | Calculation | Answer |",
        "|---|---:|---:|",
    ]
    for left, right in (
        ("injected", "exchanged"),
        ("map-pair", "map-swap"),
        ("map-pair", "map-level"),
    ):
        cells = []
        for j in range(2):
            avg, lo, hi = margin_interval(scores[left], scores[right], j)
            cells.append(f"{avg:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(row(names[left] + " minus " + names[right], *cells))
    return [*lines, ""]
