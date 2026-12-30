"""Aggregate comparisons of the two-input calculation, rounded weights and actual programs."""

import rule_vote_product_trial as t
from followups import row
from width_study import read

f, w, h, d = t.factors, t.w, t.h, t.d


def compare(data, truth, prior):
    def right(values, labels):
        if len(labels) != 864:
            raise ValueError("Wrong sample")
        return {
            i for i, (x, y) in enumerate(zip(values, labels, strict=True)) if x == y
        }

    op = [-1 if i % 4 else 1 for i in range(864)]
    number = [a * b for a, b in zip(op, truth, strict=True)]
    ok = right(data["product"], truth)
    operator = right(data["operator"], op)
    numerical = right(data["relation"], number)
    return [
        len(operator),
        len(numerical),
        len(ok - (operator | numerical)),
        len(ok),
        len(ok - prior),
        len(prior - ok),
        sum(all(i in ok for i in range(j * 12, j * 12 + 12)) for j in range(72)),
        *(sum(i % 36 // 12 == j for i in ok) for j in range(3)),
        sum(i % 4 == 3 for i in ok),
    ]


def evaluations(panel):
    refs = h.references(panel)
    lines = []
    for s in w.STUDIES:
        done = [k for k in (*s.ARMS, s.reset) if t.marker(s, k, panel).is_file()]
        if not done:
            continue
        prior = t.baseline(s, panel)
        for k in [s.PARENT, *done]:
            if k == s.PARENT:
                hits, groups = prior
                data = read(t.reference(s, panel))["data"]
            else:
                hits, groups = t.verify(s, k, panel)
                data = read(t.marker(s, k, panel))["data"]
            rate = h.PANELS[panel]
            lines.append(
                row(
                    k,
                    len(hits),
                    len(hits - prior[0]),
                    len(prior[0] - hits),
                    len(groups),
                    *(
                        sum(i % rate // (rate // 3) == j for i in hits)
                        for j in range(3)
                    ),
                    *(
                        len(refs[m][0] - hits) if m in refs else "—"
                        for m in h.fin.MODES
                    ),
                    f"{sum(data['buffers'].values()):,.2f}",
                    f"{data['seconds']:.1f}",
                )
            )
    if not lines:
        return []
    return [
        f"**{panel.capitalize()} generation.** All {h.PANELS[panel] * 24} responses require the correct decision, identifier and reading. The last subject is wind on Independent and temperature on Third. The last two loss columns count 120B successes missed at each of the teacher’s two token limits. Times cover batched generation. Reported buffer memory excludes other process allocations.",
        "",
        "| File | Complete | Gained | Lost | Groups /72 | Wave | Quake | Last subject | Lost at 24 | Lost at 768 | MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def report():
    if not f.DONE.exists():
        return []
    chosen = f.selected()
    data = f.checked()
    original = d.checked()
    truth = [1 if y == d.v.YES else -1 for x, y in d.pos.inputs()]
    prior = {k: d.summary(original[k]["answer"])["All"] for k in d.WIDTHS}
    selection = []
    rows = []
    for width, summary in chosen.items():
        for method, index in summary["selection"].items():
            selection.append(
                row(width, method, index, *summary["scores"][method][index])
            )
        for site, pred in data[width].items():
            result = compare(pred, truth, prior[width])
            direct = sum(x == y for x, y in zip(pred["direct"], truth, strict=True))
            rows.append(row(width, site, direct, *result))
    lines = [
        "### Does separating the operator and the reading help?",
        "",
        "The two directions predict which comparison is requested and whether the reading reaches the threshold. Their signs must agree for YES. The training template supplies additional supervision about the comparison wording. At test time both predictors see only the same normalized input to the feed-forward block. Direct predicts the verdict from that input with one linear readout. Low is the 1.62 GB file and Compact the 1.38 GB file.",
        "",
        "Fit on 216 original questions and withhold each station pair in turn. Select among 26 feed-forward inputs by complete six-answer sets, then complete nine-answer sets, then individual decisions, then earliest layer. This selection favors the highest calibration score.",
        "",
        "| Width | Rule | Selected layer | Six /48 | Nine /24 | Decisions /216 |",
        "|---|---|---:|---:|---:|---:|",
        *selection,
        "",
        "The next comparison covers 864 previously studied questions. The unmodified files got 760 and 507 first decisions right respectively. Direct and Product are the two decision counts at each site. Both wrong counts cases where the two mistakes cancel. Gains and losses compare the product against the unmodified file at that width. Each group requires all twelve decisions. Under includes all 216 instances of the new wording “strictly under”. There are no citations or searches in these counts.",
        "",
        "| Width | Layer | Direct | Operator | Relation | Both wrong | Product | Gained | Lost | Groups /72 | Wave | Quake | Wind | Under |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if not t.PRED.exists():
        return lines
    records = w.records()
    rows = []
    for k, item in t.checked().items():
        s = next(s for s in w.STUDIES if k in s.ARMS)
        info = records["sites"][k]
        rec = records["files"][k]
        layer = s.mapping[k][0]
        choices = data[s.width][str(layer)]["product"]
        agreement = sum(x == y for x, y in zip(choices, item["product"], strict=True))
        results = compare(item, truth, prior[s.width])
        rows.append(
            row(
                k,
                *info["pair"],
                f"{info['risk']:.5g}",
                f"{info['cosine']:.3f}",
                results[0],
                results[1],
                results[3],
                agreement,
                f"{rec['parameters']:,}",
                f"{rec['bytes']:,}",
            )
        )
    return lines + [
        "### What survives writing two quantized channels?",
        "",
        "Each candidate reuses two channels sharing the same output scales. Energy is their combined fraction of the sum of squared contributions before removal on calibration. Cosine compares the intended and written output column. Each control keeps the new four-bit input rows and either silences or reverses the three-bit output codes. Other decoded columns were verified unchanged. The old adapter ignores these two channels.",
        "",
        "The next table recomputes the two local channel responses using the reloaded four-bit rows and stored original inputs. Agreement compares the product sign with the full-precision predictor at that layer. The local verdict does not include any subsequent model computation.",
        "",
        "| File | First channel | Second channel | Energy | Cosine | Operator /864 | Relation /864 | Product /864 | Agreement /864 | Parameters | Bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *evaluations("independent"),
        *evaluations("third"),
    ]
