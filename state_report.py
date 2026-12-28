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
    import amount_response
    import answer_route_report
    import digit_report
    import digit_route
    import gate_report
    import state_completion
    import state_trace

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
        lines += tool_table(mode, limit)
    lines += state_trace.report()
    lines += state_completion.audit_report()
    lines += state_completion.report()
    lines += answer_route_report.report()
    lines += digit_route.report()
    lines += digit_report.report()
    lines += amount_response.report()
    lines += composition() + contrast_report() + gate_report.report() + overlap()
    return lines


def tool_table(mode, limit):
    lines = []
    teacher, _ = tools.checked("teacher", mode)
    available = {
        k: tools.checked(k, mode) for k in tools.ALL if tools.marker(k, mode).exists()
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
        key = (
            tools.bridge.BASE
            if k in tools.native.NARROW or k in tools.route.FILES
            else tools.BASE
        )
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
    lines += command_table(mode, limit, available)
    lines += conditional_routes(teacher, available, limit)
    lines += second_actions(mode, teacher, available)
    if mode == "direct":
        import lift_report

        lines += direction_actions(teacher, available)
        lines += lift_report.report(teacher, available)
    return lines


def direction_actions(teacher, available):
    import card_order_report as order

    axis = tools.route.axis
    if axis.KEY not in available or not set(axis.FILES) & set(available):
        return []

    def fetch(k):
        if k == "teacher":
            rows = tools.read(tools.task.marker(k, "direct"))["rows"]
            score = teacher
        else:
            rows = tools.read(tools.marker(k, "direct"))["data"]["rows"]
            score = available[k][0]
        _, _, strict, reading = order.outcomes(rows, score)
        return (
            [tuple((name, value) for name, value, _ in r["actions"]) for r in rows],
            strict,
            reading,
        )

    _, gold, reads = fetch("teacher")
    original, base, control = fetch(axis.KEY)
    lines = [
        "### Did the layer 19 direction change completed actions?",
        "",
        "We replayed the [exported adapters](reports/cognition.md#does-the-one-dimensional-effect-survive-export) in the standalone runtime. Changed counts decoded action sequences that differ from the rank-eight parent, including tool names, arguments and final answers but ignoring token counts. Invalid replies share an error label. Overlap counts strict successes on the same questions. Every file uses the same 24-token limit per turn.",
        "",
        "| File | Changed /96 | Strict /72 | Parent overlap | Teacher overlap | Reading /24 | Parent overlap | Teacher overlap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in (axis.KEY, *axis.FILES):
        if k not in available:
            continue
        actions, strict, reading = fetch(k)
        lines.append(
            row(
                tools.ALL[k],
                sum(a != b for a, b in zip(actions, original, strict=True)),
                len(strict),
                len(strict & base),
                len(strict & gold),
                len(reading),
                len(reading & control),
                len(reading & reads),
            )
        )
    return [*lines, ""]


def command_counts(panel, rows):
    from collections import Counter

    totals = Counter()
    for q, r in zip(panel, rows, strict=True):
        if q["uid"] != r["uid"]:
            raise ValueError("Question mismatch")
        if q["condition"] == "reading":
            continue
        action, arg, _ = r["actions"][0]
        if action == "facts" and arg != q["name"]:
            action = "other"
        totals[action] += 1
    return [totals[k] for k in ("facts", "other", "web", "answer", "invalid", "cutoff")]


def command_table(mode, limit, available):
    lines = [
        f"### Where does the first command fail at {limit} tokens?",
        "",
        "All 72 retrieval questions on this catalog require a card lookup first. Right and Other count catalog requests for the intended exhibit or another valid name. Web and Answer are premature. Invalid includes unrecognized names or months as well as formatting errors. Cutoff means the model did not finish. These questions differ from the activation swaps, which supply two cards and check one token.",
        "",
        "| File | Right | Other | Web | Answer | Invalid | Cutoff |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    panel = tools.task.panel()
    for k, (scores, _) in available.items():
        counts = command_counts(
            panel, tools.read(tools.marker(k, mode))["data"]["rows"]
        )
        if sum(counts) != 72 or counts[0] != scores["first"]:
            raise ValueError("Changed first command tally")
        lines.append(row(tools.ALL[k], *counts))
    return [*lines, ""]


def conditional_routes(teacher, available, limit):
    if not fit.NATIVE.keys() <= available.keys():
        return []
    parents = set.union(*(available[k][0]["tools"] for k in fit.NATIVE))
    lines = [
        f"### Which evidence conditions worked at {limit} tokens?",
        "",
        f"The agent must discover the right catalog entry itself. The measurement is missing, supplied for the right month or supplied for another month. The middle condition needs only the catalog lookup. Both other conditions require a second call. These are complete decisions, including citations. The two parent adapters together solved {len(parents)} distinct decisions. Kept counts successes within that union. New counts successes outside it.",
        "",
        "| File | Missing /24 | Right month /24 | Other month /24 | Kept | New |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, name in {
        "teacher": "120B teacher",
        **fit.NATIVE,
        **tools.mix.FILES,
        **tools.sites.FILES,
        **tools.protect.FILES,
        **tools.order.FILES,
    }.items():
        if k != "teacher" and k not in available:
            continue
        wins = (teacher if k == "teacher" else available[k][0])["tools"]
        counts = [sum(c == kind for _, c, _ in wins) for kind in tools.mix.x.CONDITIONS]
        if sum(counts) != len(wins) or max(counts) > 24:
            raise ValueError("Unexpected catalog condition")
        lines.append(row(name, *counts, len(wins & parents), len(wins - parents)))
    return [*lines, ""]


def paired_actions(panel, rows, wins):
    """Require the same exhibit, comparison direction and correct first call."""
    from collections import Counter

    by_key = {}
    counts = Counter()
    for q, record in zip(panel, rows, strict=True):
        if q["uid"] != record["uid"]:
            raise ValueError("Reordered replay")
        c = q["condition"]
        if c == "reading":
            continue
        key = (q["name"], q["above"])
        action = record["actions"]
        correct = tuple(action[0][:2]) == ("facts", q["name"])
        if c == "absent":
            counts["first"] += int(correct)
            counts["web"] += int(action[0][0] == "web")
        pair = by_key.setdefault(key, {})
        if c in pair:
            raise ValueError("Repeated condition")
        pair[c] = (action[1][0] if correct else None, (key[0], c, key[1]) in wins)
    for pair in by_key.values():
        if set(pair) != set(tools.mix.x.CONDITIONS):
            raise ValueError("Incomplete evidence states")
        (present, a), (other, b) = pair["present"], pair["other"]
        if present is None or other is None:
            continue
        counts["matched"] += 1
        counts["answer"] += int(present == "answer")
        counts["lookup"] += int(other == "web")
        counts["both"] += int(present == "answer" and other == "web")
        counts["complete"] += int(a and b)
    return counts


def second_actions(mode, teacher, available):
    if not fit.NATIVE.keys() <= available.keys():
        return []
    lines = [
        f"### Does the second action change with the evidence at {tools.MODE[mode]} tokens?",
        "",
        "The first two counts cover the 24 questions with no measurement. Catalog first requires the right exhibit. Web first counts any premature observation request. For the remaining columns, pair the matching and mismatched observations for each exhibit and comparison direction. Matched requires the correct catalog lookup first on both. Within that subset, count an answer for matching evidence, a web call for mismatched evidence, and both actions together. These actions can still have wrong arguments or conclusions. Complete requires both final decisions, sources and call sequences to be correct. The matched subsets can differ by model.",
        "",
        "| File | Catalog first /24 | Web first /24 | Matched /24 | Answer | Web | Both | Complete |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    panel = tools.task.panel()
    if len(panel) != 96:
        raise ValueError("Unexpected catalog size")
    for k, label in {
        "teacher": "120B teacher",
        **fit.NATIVE,
        **tools.mix.FILES,
        **tools.sites.FILES,
        **tools.protect.FILES,
        **tools.order.FILES,
    }.items():
        if k == "teacher":
            rows = tools.read(tools.task.marker(k, mode))["rows"]
            scores = teacher
        elif k in available:
            rows = tools.read(tools.marker(k, mode))["data"]["rows"]
            scores = available[k][0]
        else:
            continue
        v = paired_actions(panel, rows, scores["tools"])
        lines.append(
            row(
                label,
                *(
                    v[t]
                    for t in (
                        "first",
                        "web",
                        "matched",
                        "answer",
                        "lookup",
                        "both",
                        "complete",
                    )
                ),
            )
        )
    return [*lines, ""]


def composition():
    m = tools.mix
    if not m.DONE.exists():
        return []
    data = m.checked()
    lines = [
        "## Can we combine two learned tool policies at fixed rank?",
        "",
        "We [swapped down-projection updates](ACTIVATIONS.md#can-we-combine-two-adapters-without-increasing-rank) from the answers-only fit into the worked fit, one layer at a time. Six layers were selected using only the discovery margins. The controls use six random layers, the six with the smallest changes or a rank-eight approximation to the mean update across all layers. All files match one parent in bytes. Reloaded factors exactly reproduced the intervention logits on both panels, and undoing each joint edit restored the base logits.",
        "",
        "Here we supply the correct catalog call and result. The next token should start another lookup for a missing or mismatched measurement, and an answer for a matching measurement. Counts use the full vocabulary. All three requires the appropriate action in each condition for the same subject. The selection score is the mean log probability of the correct action when considering only lookup and answer. Higher is better. Discovery overlaps training. Replication changes wording and records. Both are development diagnostics.",
        "",
        "| File | Layers from answers only | Panel | Missing /12 | Right month /12 | Other month /12 | All three /12 | Score |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for k, name in {**fit.NATIVE, **m.FILES}.items():
        layers = {"steps": "None", "answers": "All", m.AVERAGE: "Blended"}.get(k)
        if layers is None:
            layers = ", ".join(map(str, data["selection"][k]))
        for panel in m.x.PANELS:
            v = data["scores"][k][panel]
            lines.append(
                row(
                    name,
                    layers,
                    panel,
                    *v["right"],
                    v["all"],
                    f"{m.merit(v['margin']):.3f}",
                )
            )
    return [*lines, ""]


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
    native = {
        k: tools.native.checked(k)
        for k in tools.native.FILES
        if tools.native.marker(k).exists()
    }
    names.update({k: tools.native.FILES[k] for k in native})
    scores = {**data["scores"], **{k: d["scores"] for k, d in native.items()}}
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
    if native:
        lines[4:4] = [
            "[Direct fits](ACTIVATIONS.md#can-learning-on-the-smaller-deployment-recover-more-than-projecting-into-it) train the same batches on the smaller file. They use the same rank as the projected updates. They have no target for internal reconstruction, so the error reductions are left blank.",
            "",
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
        if k in native:
            cells.extend(
                [
                    "–",
                    "–",
                    f"{fit.n.b.f.N * fit.d.RANK * (b.fold.WIDTH + fit.d.HIDDEN):,}",
                    f"{native[k]['bytes']:,}",
                ]
            )
        elif k in b.EDITS:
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


def group_effects(first, reverse):
    import state_contrast as c

    # Questions with opposite comparisons and measurements shared by two exhibits
    # are one sampling unit. Count them only once.
    readings = [c.split(obs) for obs in (first, reverse)]
    groups = []
    for start in range(0, 12, 2):
        values = [pair for panel in readings for pair in panel[start : start + 2]]
        groups.append(tuple(map(mean, zip(*values, strict=True))))
    return groups


def contrast_report():
    import state_contrast as c

    if not c.DONE.exists():
        return []
    records, selected = c.checked()
    labels = {
        "cut": "Cut",
        **fit.NATIVE,
        c.m.SELECTED: c.m.FILES[c.m.SELECTED],
        "loss": f"Replace layer {selected['loss']}",
        "shift": f"Replace layer {selected['shift']}",
        "quiet": f"Replace layer {selected['quiet']}",
    }
    lines = [
        "## Does a change of wording move the preference for another lookup?",
        "",
        "We [crossed two phrasings with three catalogs](ACTIVATIONS.md#can-the-student-notice-a-mismatch-yet-still-choose-the-wrong-action) after supplying the correct first lookup. A is the original catalog. B changes evidence and names. C renames and reassigns records from B. Wording I starts with the exhibit. Wording II starts with a question about the exhibit. Both ask the same comparison in both directions. These are development records.",
        "",
        "We measure the log odds of starting a lookup versus an answer. Sensitivity is how much the log odds increase when the supplied observation belongs to the other month. Midpoint averages the log odds for a matching and a mismatched observation. A model can prefer a lookup in both cases despite positive sensitivity. Both measurements average the two directions and both exhibits in a pair. Up counts pairs whose midpoint increased from wording I to II. Complete requires the correct first token in all three conditions, including when no observation is supplied. It counts 12 exhibits in two directions separately.",
        "",
        "| File | Catalog | Sensitivity I | Sensitivity II | Midpoint I | Midpoint II | Up /6 | Complete I /24 | Complete II /24 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in labels.items():
        for book in c.BOOKS:
            values = [
                [records[key][f"{book}-{p}-{i}"] for i in (0, 1)] for p in c.PHRASES
            ]
            a, b = [group_effects(*v) for v in values]
            lines.append(
                row(
                    name,
                    book,
                    *(
                        f"{mean(r[col] for r in panel):+.2f}"
                        for col in (0, 1)
                        for panel in (a, b)
                    ),
                    sum(j[1] > i[1] for i, j in zip(a, b, strict=True)),
                    *(sum(obs["all"] for obs in v) for v in values),
                )
            )
    lines += [
        "",
        "### Do individual layer effects repeat on the other catalogs?",
        "",
        "Each intervention replaces only one down-projection update in the worked fit with the corresponding answers-only update. The first intervention maximized the loss of sensitivity in discovery. The second moved the midpoint furthest among the remaining sites. The third moved both measures least among those left. Differences are relative to the worked fit, averaged over both wordings. The counts show how many of the six paired exhibits move down or up. Catalog A includes the selection examples.",
        "",
        "| Intervention | Catalog | Sensitivity change | Decreased /6 | Midpoint change | Increased /6 | Decreased /6 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key in selected:
        for book in c.BOOKS:

            def pooled(arm, book=book):
                panels = [
                    group_effects(*(records[arm][f"{book}-{p}-{i}"] for i in (0, 1)))
                    for p in c.PHRASES
                ]
                return [
                    tuple(map(mean, zip(*pair, strict=True)))
                    for pair in zip(*panels, strict=True)
                ]

            delta = [
                (a - c0, b - d)
                for (a, b), (c0, d) in zip(pooled(key), pooled("steps"), strict=True)
            ]
            gap, shift = zip(*delta, strict=True)
            lines.append(
                row(
                    labels[key],
                    book,
                    f"{mean(gap):+.3f}",
                    sum(z < 0 for z in gap),
                    f"{mean(shift):+.3f}",
                    sum(z > 0 for z in shift),
                    sum(z < 0 for z in shift),
                )
            )
    return [*lines, ""]
