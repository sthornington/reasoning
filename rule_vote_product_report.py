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


def complete_comparisons(hits, panel):
    # The four wordings repeat at each offset for one station and subject.
    size = h.PANELS[panel] // 3
    return {
        (group, wording)
        for group in range(72)
        for wording in range(4)
        if all(i in hits for i in range(group * size + wording, (group + 1) * size, 4))
    }


def evaluations(panel, studies=w.STUDIES):
    refs = h.references(panel)
    lines = []
    for s in studies:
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
                    len(complete_comparisons(hits, panel)),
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
        "Comparisons require correct answers and citations for one wording at all three or five values, including equality. Groups require that result for all four wordings.",
        "",
        "| File | Complete | Gained | Lost | Comparisons /288 | Groups /72 | Wave | Quake | Last subject | Lost at 24 | Lost at 768 | MiB | Seconds |",
        "|---|" + "---:|" * 12,
        *lines,
        "",
    ]


def transitions(replies, silent, products, questions):
    def leading(reply):
        parts = reply[0].split(maxsplit=1)
        return {"YES": 1, "NO": -1}.get(parts[0] if parts else "", 0)

    right = missing = unfinished = agree = toward = away = gained = lost = 0
    for current, base, sign, (_, gold) in zip(
        replies, silent, products, questions, strict=True
    ):
        if sign not in (-1, 1) or gold[0] not in ("YES", "NO"):
            raise ValueError("Invalid comparison")
        x, y = leading(current), leading(base)
        valid = h.fin.grade(current, gold, 24) == "correct"
        prior = h.fin.grade(base, gold, 24) == "correct"
        correct_word = x == (1 if gold[0] == "YES" else -1)
        right += correct_word
        missing += x == 0
        unfinished += correct_word and not valid
        agree += x == sign
        toward += x == sign and y == -sign
        away += x == -sign and y == sign
        gained += valid and not prior
        lost += prior and not valid
    return right, missing, unfinished, agree, toward, away, gained, lost


def controls():
    panel = "independent"
    questions = h.cases(panel)
    rounded = t.checked()
    rows = []

    def replies(s, k):
        t.verify(s, k, panel)
        return read(t.marker(s, k, panel))["data"]["replies"]

    for s in w.STUDIES:
        for layer in w.LAYERS:
            prefix = f"{s.prefix}-{layer}-"
            if not t.marker(s, prefix + "off", panel).exists():
                continue
            silent = replies(s, prefix + "off")
            local = rounded[prefix + "on"]["product"]
            for mode in ("off", "on", "reverse"):
                k = prefix + mode
                if not t.marker(s, k, panel).exists():
                    continue
                responses = silent if mode == "off" else replies(s, k)
                rows.append(row(k, *transitions(responses, silent, local, questions)))
    if not rows:
        return []
    return [
        "### Where did the two channels change the answer?",
        "",
        "Each row covers 864 batched replies. Right counts correct leading words, even when the rest of the answer fails. Other means the first word was neither YES nor NO. Failed after right includes every incorrect completion after the correct first word.",
        "",
        "Agree compares the first word to the local product reconstructed from the original prompt states and rounded rows. Toward and Away count direct YES to NO or NO to YES switches relative to the silenced output at that site. The reference sign stays fixed even when we reverse the output. Gains and losses require the whole answer including the evidence and also use the silenced control. The edit acts on all positions, so the generated answer need not follow the reconstructed sign.",
        "",
        "| File | Right | Other | Failed after right | Agree | Toward | Away | Gained | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def tool_retention(studies):
    import rule_anchor_report as a
    import rule_math_guard_report as guard
    import rule_transfer_work as work

    rows = []
    if not any(a.trial.marker(s.ARMS[1], "direct").exists() for s in studies):
        return []
    convert, direct, labels = a.headings("direct")
    longer = convert(work.work.target(work.work.MODE))
    for s in studies:
        if not a.trial.marker(s.ARMS[1], "direct").exists():
            continue
        for key in (s.PARENT, s.plain, *s.ARMS):
            if not a.trial.marker(key, "direct").exists():
                continue
            current = convert(a.trial.checked(key, "direct")[0])
            if key == s.PARENT:
                base = current
            for label in labels:
                changes = guard.changes(
                    base[label][1], current[label][1], direct[label][1], longer[label][1]
                )
                rows.append(row(key, label, *changes))
    return [
        "### Which searches did the model keep with the new constraints?",
        "",
        "All students use 24 tokens per action on the same 192 searches and 48 readings. Gained and lost compare with the unedited model of the same width. Lost 24 and Lost 768 restrict the losses to cases the 120B teacher solved at each budget. Missed 768 includes every longer-budget teacher success that the student missed. The teacher solved 47 searches at 24 tokens and 188 at 768 tokens.",
        "",
        "| File | Task | Solved | Gained | Lost | Lost 24 | Lost 768 | Missed 768 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def conditional():
    import dense_report
    import rule_vote_allowance as allowance
    import rule_vote_bits_replay as bits_replay
    import rule_vote_bits_trial as bits_trial
    import rule_vote_blind as blind
    import rule_vote_conditional as c
    import rule_vote_recode as inside
    import rule_vote_round_replay as round_replay
    import rule_vote_scope as scope

    if not c.DONE.exists():
        return []
    records = c.records()
    rows = []
    for s in c.STUDIES:
        for key in (s.plain, *s.ARMS):
            correct, *strength = records["metrics"][key]
            rows.append(row(key, correct, *(f"{v:.4f}" for v in strength)))
    return [
        "### Can the two channels wait until the measurement arrives?",
        "",
        "Keep the same final layer, channels, output columns and adapter. Number changes just the numerical input. Both also changes the operator input. Random rotates both changes while preserving their lengths and inner product before quantization. All three preserve the original response on complete calibration inputs before rounding. Each file has the same parameter count and byte size as its original.",
        "",
        "Measure the mean absolute product inside the two channels after reloading the quantized files. The 216 complete histories and 108 earlier histories came from the same twelve training pairs. The other 108 earlier histories are from twelve different pairs. Earlier histories still require a card or an archive lookup. Held-out strength measures how much of this signal remains before receiving evidence. Only a subsequent search test can establish whether that matters.",
        "",
        "| Model | Complete signs right /216 | Complete strength | Earlier training strength | Earlier held-out strength |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
        *evaluations("independent", c.STUDIES),
        *evaluations("third", c.STUDIES),
        *tool_retention(c.STUDIES),
        *blind.report(),
        *bits_trial.report(),
        *bits_replay.report(),
        *round_replay.report(),
        *inside.report(),
        *scope.report(),
        *scope.report(allowance.MODE),
        *allowance.report(),
        *dense_report.report(),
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
        *controls(),
        *conditional(),
    ]
