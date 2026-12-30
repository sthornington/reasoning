"""Paired effects of adding or withholding layers and independent deployment scores."""

from statistics import mean

import dense_select as s
from followups import row
from width_study import read

m, t, d = s.m, s.t, s.d


def aggregate(stats):
    impact = m.effects(stats)
    return [(mean(x), mean(y)) for x, y in impact]


def consistency(fit, held):
    first = m.selection(fit)["order"]
    second = m.selection(held)["order"]
    overlaps = len(set(first[:8]) & set(second[:8]))
    n = len(first)
    rank = 1 - 6 * sum((i - second.index(k)) ** 2 for i, k in enumerate(first)) / (
        n * (n * n - 1)
    )
    return overlaps, rank


def panel_result(label, score):
    losses, hits = score
    return row(
        label,
        *(f"{v:.4f}" for v in losses),
        f"{mean(losses):.4f}",
        sum(hits[-2:]),
        sum(hits),
    )


def report():
    if not m.CHOICE.is_file():
        return []
    fit = m.checked("fit")
    ranks = m.selection(fit)
    if ranks != read(m.CHOICE)["selection"]:
        raise ValueError("Changed ranks")
    lines = [
        "### Which corrections helped at both ends of the layer sweep?",
        "",
        "We [intervened on each layer](ACTIVATIONS.md#which-of-the-26-layer-corrections-should-we-keep) in the same compressed file. Add measures the reduction in mean target loss when correcting just that layer. Keep measures the cost of removing it from the fully corrected model. Positive numbers favor the correction. Rank combines the ordering by effect within each of eight domains under each intervention. Loss is in nats per scored token. The probes include supplied work and measure local decisions. The tool adapter is active only on the two tool domains.",
        "",
    ]
    matched = s.records() if s.DONE.is_file() else None
    if matched:
        data = t.edits.records()
        details = []
        for k, kind in zip(d.SUBSETS, s.SELECTIONS, strict=True):
            plan = s.plans(ranks)[k]
            count = sum(data["matrices"][key]["counts"][1] for key in plan)
            details.append(
                row(
                    k,
                    ", ".join(map(str, ranks[kind])),
                    f"{count:,}",
                    f"{matched['files'][k]['bytes']:,}",
                )
            )
        lines.extend(
            [
                "| File | Layers starting from zero | Codes changed | Bytes without adapter |",
                "|---|---|---:|---:|",
                *details,
                "",
            ]
        )
    train = aggregate(fit)
    replicated = m.marker("check").is_file()
    test = [None] * 26
    other = []
    if replicated:
        held = m.checked("check")
        test = aggregate(held)
        other = m.selection(held)["order"]
        overlap, rho = consistency(fit, held)
        lines.extend(
            [
                f"The two rankings share {overlap} of eight highest layers. Spearman rank correlation across 26 layers is {rho:+.3f}. The held ranks are diagnostic. We kept the original eight layers fixed. The mean effects of adding and keeping a correction differ in sign at {sum(x * y < 0 for x, y in train)} layers on the fit split and {sum(x * y < 0 for x, y in test)} on the held split.",
                "",
            ]
        )
    lines.extend(
        [
            "| Layer | Rank | Add | Keep | Held rank | Held add | Held keep |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for i, key in enumerate(ranks["order"]):
        later = (
            [other.index(key) + 1, *(f"{v:+.5f}" for v in test[key])]
            if replicated
            else ["—"] * 3
        )
        lines.append(row(key, i + 1, *(f"{v:+.5f}" for v in train[key]), *later))
    lines.extend(
        [
            "",
            "Each split has 64 training histories with two scored decisions per history. Correct counts exact top-token choices. Tools counts the subset from requests and verdicts. All configurations use the same vocabulary. Each scan returns to both starting configurations and requires identical predictions and losses.",
            "",
            "| Split and correction | Logic | Riddle | Arithmetic | Order | Grid | Evidence | Request | Verdict | Mean | Tools /32 | Correct /128 |",
            "|---|" + "---:|" * 11,
            panel_result("Fit uniform", fit[0]),
            panel_result("Fit all", fit[27]),
        ]
    )
    if replicated:
        for label, i in (
            ("Held uniform", 0),
            ("Held all", 27),
            ("Held high", 54),
            ("Held low", 55),
            ("Held random", 56),
        ):
            lines.append(panel_result(label, held[i]))
    if s.REPLAY.is_file():
        raw = s.validate()
        lines.append(
            panel_result("Held matched", m.summarize(raw[d.SUBSETS[-1]], m.panel()[1]))
        )
        lines.extend(
            [
                "",
                "A separate reader loaded the exported files with no in-memory swaps. For uniform, all, high, low and random, every predicted token and target loss matched the in-memory intervention. We measured the matched control on disk under the same conditions.",
            ]
        )
    return [*lines, ""]


def year():
    order = (*t.ORDER, *s.ORDER, *d.DECISIONS, d.RETURN, *d.ROW_EDITS, *d.FLOW_ORDER)
    done = [k for k in order if t.marker(k, "year").is_file()]
    if not done:
        return []
    season = t.search.season
    target = t.search.year.other.categories(season.checked("teacher")[0]["teacher"])
    refs = {k: r[1] for k, r in target.items()}
    rows = []
    for k in done:
        values = t.checked(k, "year")
        if k == d.ORIGINAL:
            original = values
        data = read(t.marker(k, "year"))["data"]
        seconds = sum(data[key]["seconds"] for key in ("first", "second"))
        for task in ("Search", "Read", "Paired search"):
            name = "Both " + task
            sol = values[name]
            before = original[name]
            rows.append(
                row(
                    k,
                    task,
                    len(values["Familiar " + task]),
                    len(values["Reworded " + task]),
                    len(sol),
                    len(sol - before),
                    len(before - sol),
                    len(refs[name]),
                    len(refs[name] - sol),
                    f"{seconds:.1f}",
                    f"{sum(data['buffers'].values()):,.2f}",
                )
            )
    return [
        "### Do the corrections transfer to a different year and wording?",
        "",
        "Each model sees the same records in the second year and has 24 tokens per action. The students use the same tool adapter. Both requires success with each wording. The panel contains 120 searches, 24 readings and 60 pairs of searches with opposite questions. Gains and losses compare with the organized source under both wordings. Missed counts teacher successes absent from each file. Seconds and MiB cover the entire run for that file.",
        "",
        "| File | Task | Familiar | Reworded | Both | Gained | Lost | Teacher | Missed | Seconds | MiB |",
        "|---|---|" + "---:|" * 9,
        *rows,
        "",
    ]
