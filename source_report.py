"""Aggregate the effects of changing the precision of organized weights."""

from statistics import mean

import source_trial as t
from choice_report import summary
from followups import row
from width_study import read

s, e = t.s, t.e


def mapping():
    data = s.verified()
    m = data["measurements"]
    plans, scores = m["plans"], m["scores"]
    show = {"parent": "Trained Q4", "sorted": "Sorted file", **s.ARMS}
    choices, results = [], []
    for arm, plan in plans.items():
        prediction = sum(m["effects"][kind][i] for i, kind in s.choices(plan).items())
        observed = [
            mean(scores[arm][k]["score"]) - mean(scores["sorted"][k]["score"])
            for k in s.SPLITS
        ]
        choices.append(
            row(
                show[arm],
                *(", ".join(map(str, plan[k])) for k in s.ORDER),
                *(f"{x:+.4f}" for x in [prediction, *observed]),
            )
        )
    for split, label in zip(s.SPLITS, ("Selection", "Replication"), strict=True):
        for arm, title in show.items():
            score = scores[arm][split]
            results.append(
                row(
                    label,
                    title,
                    f"{mean(score['score']):.4f}",
                    *(score[x] for x in ("lookup", "answer", "joint")),
                )
            )
    sites = []
    for i in range(s.N):
        sites.append(
            row(
                i,
                *(f"{m['effects'][k][i]:+.4f}" for k in s.ORDER),
                *(s.choices(plans[a]).get(i, "–") for a in s.ARMS),
            )
        )
    return [
        "## Can we keep the decision to seek evidence in a smaller file?",
        "",
        "Each comparison asks the model to fetch a missing observation, then asks the same question with that observation supplied. We changed one feed-forward output at a time in the sorted model. We used six alternating exhibits to choose layers and held out the other six for replication. Each exhibit has two opposite comparisons. Replication also changes the threshold.",
        "",
        "The score averages the log probability of preferring a lookup when necessary and an answer when possible, restricted to candidate starting tokens. Higher is better. A word can start with W and still fail to form a command. The standalone call tests below check the complete action.",
        "",
        "### Which layers received more precision?",
        "",
        f"Every proposed allocation uses {data['config']['bytes']:,} bytes and {data['config']['parameters']:,} stored parameters including padding. Only the down projections change. Three layers use Q4_K, four use Q2_K and the other nineteen keep Q3_K. Layer numbering starts at zero. Each file was reopened and checked tensor by tensor.",
        "",
        "The prediction adds the effects measured separately on the selection prompts. The next columns measure all seven changes together against the sorted file. For each allocation, replacing activations and changing weights produced identical logits in the reconstructed model. Reverting each edit restored the prior outputs.",
        "",
        "| Allocation | Q4_K layers | Q2_K layers | Predicted | Measured | Replicated |",
        "|---|---|---|---:|---:|---:|",
        *choices,
        "",
        "The reconstructed model uses BF16 arithmetic and restores the original channel order. Runtime rounding in a deployed file can change the winner. Lookup and Answer count expected first tokens in the two conditions. Both counts the comparisons where both choices were appropriate.",
        "",
        "| Panel | File | Mean score | Lookup /12 | Answer /12 | Both /12 |",
        "|---|---|---:|---:|---:|---:|",
        *results,
        "",
        "The following changes in selection score come from individual layer interventions. High and low show which changes were applied together in each file.",
        "",
        "| Layer | Q4_K change | Q2_K change | Source choice | Projection error | Random locations |",
        "|---:|---:|---:|---|---|---|",
        *sites,
        "",
    ]


def deployed():
    rows, costs = [], []
    panels = {}
    for label, mark, check in [
        ("Direct", lambda k: e.marker(k, "direct"), lambda k: e.verify(k, "direct")),
        ("Reworded", t.marker, t.verify),
        (
            "Deliberating",
            lambda k: e.marker(k, "deliberating"),
            lambda k: e.verify(k, "deliberating"),
        ),
    ]:
        results = {k: summary(check(k)) for k in t.MODELS if mark(k).exists()}
        if e.TRAINED not in results:
            continue
        panels[label] = results
        ref = results[e.TRAINED]["web"][-1]
        for k, v in results.items():
            web, read_only = v["web"][-1], v["read"][-1]
            rows.append(
                row(
                    label,
                    t.MODELS[k],
                    len(v["web"][0]),
                    len(v["web"][3]),
                    len(web),
                    len(ref - web),
                    len(web - ref),
                    len(read_only),
                    len(web & read_only),
                    len(v["catalog"][-1]),
                    len(v["both"][-1]),
                )
            )
            r = read(mark(k))["resources"]
            if r:
                costs.append(
                    row(
                        label,
                        t.MODELS[k],
                        f"{r['buffers']['model']:,.1f}",
                        f"{sum(r['buffers'].values()):,.1f}",
                        f"{r['seconds']:.2f}",
                    )
                )
    return [
        "### Does the deployed file actually call the right tool?",
        "",
        "Original order, Whole blocks and Sorted file use Q3_K throughout the down projections. Source choice sorts all 26 layers. Sort none, Sort seven and Sort nineteen keep exactly the same precision in every layer as Source choice. They sort no layers, only the seven reassigned layers, or only the other nineteen, respectively. Projection error and Random locations also sort all layers and change which receive extra precision. The Q3 sort seven and Q3 sort nineteen files use the same two groups with every down projection kept at Q3_K.",
        "",
        "Each panel uses the same twelve records. The reworded panel changes the question and thresholds. It tests instruction sensitivity on familiar sources. Direct and reworded allow 24 tokens per action. Deliberation allows 768. A row covers 96 questions.",
        "",
        "Request counts correct first calls with the right month when only the web record is missing. Complete also requires a correct grounded answer without unnecessary calls. Later columns count exhibits where both opposite comparisons succeeded, out of twelve. Lost and New compare web pairs with trained Q4 in that panel. Joint requires passing both web and reading pairs. Catalog and Both refer to the missing records.",
        "",
        "| Panel | File | Request /24 | Complete /24 | Web | Lost | New | Read | Joint | Catalog | Both |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *consistent(panels),
        "GPU totals include the model, compute and cache buffers reported by the server. Seconds sum generation calls across all questions. Files that skip a lookup can finish earlier because they make fewer calls.",
        "",
        "| Panel | File | Model MiB | Total MiB | Seconds |",
        "|---|---|---:|---:|---:|",
        *costs,
        "",
    ]


def consistent(panels):
    if not {"Direct", "Reworded"} <= panels.keys():
        return []
    a, b = panels["Direct"], panels["Reworded"]

    def common(k):
        return [a[k][kind][-1] & b[k][kind][-1] for kind in ("web", "read")]

    source = set.intersection(*common(e.TRAINED))
    rows = []
    for k, title in t.MODELS.items():
        if k not in a or k not in b:
            continue
        web, reading = common(k)
        both = web & reading
        held = {i for i in both if i % 2}
        rows.append(
            row(
                title,
                len(a[k]["web"][0] & b[k]["web"][0]),
                len(web),
                len(reading),
                len(both),
                len(held),
                len(both & source),
                len(source - both),
                len(both - source),
            )
        )
    return [
        "### Which successes hold across both versions?",
        "",
        "Request requires the right web call in the same comparison under both instructions. Each web or reading success needs four correct answers for one exhibit. All eight requires both. The replication column restricts those eight-answer successes to the six exhibits excluded from layer selection. The final columns compare all eight with trained Q4 across all twelve exhibits. Repeated questions about one exhibit are related observations.",
        "",
        "| File | Request /24 | Web /12 | Read /12 | All eight /12 | Replication /6 | Kept | Lost | New |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def guards():
    rows = []
    ref = None
    for k, title in t.MODELS.items():
        if k == "teacher" or not t.matched.marker(k).exists():
            continue
        n, a, b = t.matched.score(t.matched.checked(k))
        complete = a & b
        if k == e.TRAINED:
            ref = complete
        if ref is not None:
            rows.append(
                row(
                    title,
                    n,
                    len(a),
                    len(b),
                    len(complete),
                    len(ref & complete),
                    len(ref - complete),
                    len(complete - ref),
                )
            )
    if not rows:
        return []
    return [
        "### What happens to an unrelated rule?",
        "",
        "Each of 96 starts requires six answers across two equivalent corrections. The last three columns compare all-six successes with trained Q4. Each file uses the same 24-token limit.",
        "",
        "| File | Answers /576 | Fifth /96 | Sixth /96 | All six /96 | Kept | Lost | New |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def live_results():
    import block_cut as cut
    import live_reserve as live
    from logic_report import compare_retention, live_scores
    from reasoning_guard_report import TITLES

    if not live.path(e.SORTED, "reserve").exists() and not any(
        live.path(k, "reserve").exists() for k in s.KEYS
    ):
        return []
    reference = live_scores(e.TRAINED, "reserve")[0]
    teacher = live_scores("teacher", "ordinary")[0]
    rows, details = [], []
    for k, title in {**t.MODELS, **cut.ALL, **live.ADAPTED}.items():
        if k == "teacher" or not live.path(k, "reserve").exists():
            continue
        actual, data = live_scores(k, "reserve")
        counts = compare_retention(reference, actual, teacher)
        for skill, diffs in counts.items():
            details.append(
                row(
                    title,
                    TITLES[skill],
                    len(reference[skill]),
                    len(actual[skill]),
                    len(teacher[skill]),
                    *diffs,
                )
            )
        rows.append(
            row(
                title,
                sum(len(v) for a, v in actual.items() if a != "game"),
                sum(len(teacher[a] - v) for a, v in actual.items() if a != "game"),
                len(actual["game"]),
                len(teacher["game"] - actual["game"]),
                f"{sum(data['buffers'].values()):,.1f}",
                f"{sum(dt for dt, _ in data['calls']):.1f}",
            )
        )
    return [
        "### Does the source edit preserve reasoning and play?",
        "",
        "This independent panel uses 768 tokens per reply. Students reserve space for a final answer. Misses count successes by the 120B teacher that the student loses. Memory totals the reported GPU buffers. Time sums generation calls.",
        "",
        "| File | Pairs /112 | Pair misses | Wins /24 | Game misses | MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Kept, Lost and New compare matched cases with trained Q4. The last two columns restrict the losses and gains to teacher successes.",
        "",
        "| File | Skill | Q4 | File score | Teacher | Kept | Lost | New | Missed | Teacher lost | Teacher gained |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *details,
        "",
    ]


def report():
    if not s.DONE.is_file():
        return []
    return [*mapping(), *deployed(), *guards(), *live_results()]
