"""Aggregate effects of measurement swaps, reloaded deployments, and blind trials."""

import random
from math import comb
from statistics import mean

import dense_blind as b
import dense_map_report as prior
import dense_stage_report as stage
from followups import row
from width_study import read

v, f, t, d = b.v, b.files, b.t, b.d


def paired_interval(values):
    # Resample whole exhibits, keeping operator, target and distractor together.
    rng = random.Random(317152)
    if len(values) != 8:
        raise ValueError("Expected eight families")
    means = sorted(sum(rng.choices(values, k=8)) / 8 for _ in range(1000))
    return means[24], means[974]


def panel_row(label, scores, reference):
    losses, families = scores
    delta = [x - y for x, y in zip(reference[0], losses, strict=True)]
    lo, hi = paired_interval(delta)
    return row(
        label,
        *(sum(a[key] for a in families) for key in ("correct", "pairs", "digit")),
        *(
            f"{mean(a[key] for a in families):.3f}"
            for key in ("relevant", "other", "loss", "risk")
        ),
        f"{mean(delta):+.3f}",
        f"{lo:+.3f} to {hi:+.3f}",
    )


def sign_test(up, down):
    n = up + down
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(up, down) + 1)) / 2**n)


def reversals(results, inputs):
    def score(predictions):
        hit = {
            i
            for i, (pred, q) in enumerate(zip(predictions, inputs, strict=True))
            if pred[0] == q[3]
        }
        # Within each block of four, adding two flips only the requested reading.
        return {i for i in hit if i % 4 < 2 and i + 2 in hit}

    winner = score(results[d.DECISIONS[0]])
    lines = [
        "The next table compares the selected eight with each other file on the second set. A gain requires a whole reversal pair the comparison file missed. Up and Down count exhibits with a net change in pairs. The two-sided sign test uses those exhibits only. Treat these comparisons as exploratory.",
        "",
        "| Compared with | Pairs gained | Pairs lost | Up | Down | Tied | Sign test p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, raw in results.items():
        if k == d.DECISIONS[0]:
            continue
        other = score(raw)
        change = [
            sum((i in winner) - (i in other) for i in range(j, j + 8))
            for j in range(0, 64, 8)
        ]
        up = sum(x > 0 for x in change)
        down = sum(x < 0 for x in change)
        lines.append(
            row(
                k,
                len(winner - other),
                len(other - winner),
                up,
                down,
                8 - up - down,
                f"{sign_test(up, down):.3f}",
            )
        )
    return [*lines, ""]


def report():
    if not v.CHOICE.is_file():
        return []
    choice = v.chosen()
    fit = v.checked("fit")
    held = v.checked("check") if v.marker("check").is_file() else None
    comparisons = []
    before = v.m.chosen()["top"]
    overlap = len(set(choice["top"]) & set(before))
    lines = [
        "### Can the model distinguish the requested reading from a distractor?",
        "",
        "The [paired measurement test](ACTIVATIONS.md#which-layers-protect-a-verdict-when-two-records-compete) changes one digit at a time. Both records are present after a fixed sequence of correct calls. The trained adapter stays active. Each set contains eight exhibits, two comparison directions, two requested values and two distractor values. Reading the final digit uses a correct answer prefix. The verdict has no answer prefix.",
        "",
        f"The selection for the new test shares {overlap} of eight layers with the mixed-domain ranking. The layer index starts at zero. The control changes the same number of codes in the same layers as the highest eight, at other coordinates.",
        "",
    ]
    if f.DONE.is_file():
        info = f.records()["files"]
        plan = f.config()["plan"]
        edits = t.edits.records()["matrices"]
        lines.extend(
            [
                "| File | Layers | Codes changed | Bytes without adapter |",
                "|---|---|---:|---:|",
                *(
                    row(
                        k,
                        ", ".join(map(str, choice[arm])),
                        f"{sum(edits[x]['counts'][1] for x in plan[k]):,}",
                        f"{info[k]['bytes']:,}",
                    )
                    for k, arm in zip(d.DECISIONS, v.s.SELECTIONS, strict=True)
                ),
                "",
            ]
        )
    results = [
        panel_row("Fit uniform", fit[0], fit[0]),
        panel_row("Fit all", fit[27], fit[0]),
    ]
    if held:
        share, rho = prior.consistency(fit, held)
        lines.extend(
            [
                f"On different names, months, card numbers and wording, {share} of the highest eight layers repeated. Spearman rank correlation was {rho:+.3f}. All exports use the original selection.",
                "",
            ]
        )
        for label, i in (
            ("uniform", 0),
            ("all", 27),
            ("high", 54),
            ("low", 55),
            ("random", 56),
        ):
            results.append(panel_row("Held " + label, held[i], held[0]))
        if f.REPLAY.is_file():
            measured = f.validate()
            inputs = v.data.checked()[1]
            comparisons = reversals(measured, inputs)
            for key in (*f.REFERENCE, d.DECISIONS[3]):
                if key not in f.OVERLAP:
                    results.append(
                        panel_row(
                            "Held " + key, v.summarize(measured[key], inputs), held[0]
                        )
                    )
            lines.extend(
                [
                    "A second reader loaded nine files without changing any matrices and repeated each measurement. For all five overlapping configurations, every token choice, loss and verdict margin agreed with the in-memory intervention.",
                    "",
                ]
            )
    lines.extend(
        [
            "Pairs require the correct verdict on both sides of the threshold with the distractor fixed. Target is the average signed change in the YES minus NO logit difference when the requested measurement increases, oriented to the question. Other is the absolute shift when only the distractor changes. Larger Target and smaller Other indicate better discrimination.",
            "",
            "Loss is the mean negative log probability of the correct verdict in nats. Worst takes the largest loss among the four measurement combinations for each exhibit and question direction, then averages those maxima. Gain is the reduction in Worst versus uniform compression on the same set. The 95% interval uses 1,000 bootstrap samples of whole exhibits. The small panels and many comparisons make the intervals exploratory.",
            "",
            "| Condition | Verdict /64 | Pairs /32 | Digit /64 | Target | Other | Loss | Worst | Gain | 95% interval |",
            "|---|" + "---:|" * 9,
            *results,
            "",
            "Add is the change in Worst from correcting one layer alone. Keep is the cost of withholding it when all others are corrected. Both are positive when the correction helps. Ranking combines the order of these two effects within each of the eight exhibits.",
            "",
            "| Layer | Rank | Add | Keep | Held rank | Held add | Held keep |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    effects = prior.aggregate(fit)
    if held:
        other = prior.aggregate(held)
        ranks = v.selection(held)["order"]
    for rank, k in enumerate(choice["order"], 1):
        later = (
            [ranks.index(k) + 1, *(f"{a:+.4f}" for a in other[k])]
            if held
            else ["—"] * 3
        )
        lines.append(row(k, rank, *(f"{a:+.4f}" for a in effects[k]), *later))
    return [*lines, "", *comparisons]


def broken():
    if not t.marker(d.PACKED, "tools").is_file():
        return []
    import dense_report as r

    g = t.search.c.g
    cat = read(g.h.x.h.SNAPSHOT)
    base = {}
    rows = []
    for k in (*t.ORDER, *v.s.ORDER, *f.ORDER, *d.ROW_EDITS, *d.FLOW_ORDER):
        if not t.marker(k, "tools").is_file():
            continue
        doc = read(t.marker(k, "tools"))["data"]
        correct = t.checked(k, "tools")["search"]
        state = r.diagnostic(doc, correct)
        counts = [0] * 5
        for key, label, bench in (
            ("first", "Search A", g.t.task),
            ("second", "Search B", g),
        ):
            for q, entry in zip(bench.panel(), doc[key]["rows"], strict=True):
                case = (label, (q["name"], q["condition"], q["above"]))
                if q["need"] == "read" or state[case] != "answer":
                    continue
                y, z, a = entry["actions"][-1][1].split()
                wrong = y != g.e.target(q, cat)
                ref = z != q["card"] or float(a) != cat[q["month"]]["magnitude"]
                if not wrong and not ref:
                    raise ValueError("Incorrectly classified final answer")
                counts[2 if wrong and ref else 0 if wrong else 1] += 1
                if k in (d.ORIGINAL, t.LAST):
                    continue
                compare = d.ORIGINAL if k == d.PACKED else d.PACKED
                if case in base[compare]:
                    counts[3 + int(ref)] += 1
        if sum(counts[:3]) != sum(stage == "answer" for stage in state.values()):
            raise ValueError("Unclassified final error")
        base[k] = correct
        if k not in (t.LAST, d.BACK, d.RETURN, d.STAGE_RESET, d.MARGIN_RESET, d.FLOW_RESET):
            rows.append(row(k, *counts))
    return [
        "### Did the verdict or the citation fail?",
        "",
        "These are autonomous searches with the trained adapter on the two original catalogs. After the right calls in the right order, we check the verdict, card number and numeric measurement separately. Citation covers either numeric field. The last two columns count newly lost searches at that step, grouping all citation errors together. Uniform compares with the organized parent. The other edits compare with uniform.",
        "",
        "| File | Verdict only | Citation only | Both | New verdict only | New with citation error |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def blind():
    lines = []
    for mode, order in ((b.SHORT, (*b.ORDER, *d.ROW_EDITS)), (b.LONG, b.BOTH)):
        if not b.marker(b.TEACHER, mode).is_file():
            continue
        done = [k for k in (b.TEACHER, *order) if b.marker(k, mode).is_file()]
        scores = {k: b.checked(k, mode) for k in done}
        mode_label = "24" if mode == b.SHORT else "768"
        lines.extend(
            [
                f"### Can each model find a changed measurement at {mode_label} tokens per action?",
                "",
                "The separate private simulation uses new exhibit names, cards and observations. Each model must select its own sources. Each of the 64 searches has a matched reading with the evidence present from the start. Correct searches need both calls, in order, the right verdict and both citations. A pair requires two correct outcomes for opposite readings. Missed counts the teacher’s successes absent from that student at the same budget. Lost compares with the organized parent. Elapsed seconds cover batched generation and local tool execution. MiB totals reported student server buffers.",
                "",
                "| File | Task | Correct | Teacher missed by student | Lost vs parent | Seconds | MiB |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for k, groups in scores.items():
            rec = read(b.marker(k, mode))["data"]
            for key, solved in groups.items():
                lines.append(
                    row(
                        k,
                        key,
                        len(solved),
                        len(scores[b.TEACHER][key] - solved),
                        "—"
                        if k == b.TEACHER
                        else len(scores[d.ORIGINAL][key] - solved),
                        f"{rec['seconds']:.1f}",
                        f"{sum(rec['buffers'].values()):,.2f}"
                        if "buffers" in rec
                        else "—",
                    )
                )
        lines.append("")
        lines.extend(stage.failure_rows(scores, mode))
        if d.STAGE[0] in scores:
            lines.extend(
                [
                    "The stage edits are follow-up evaluations added after the original comparison was sealed. They use the same tasks and scorer.",
                    "",
                ]
            )
    return lines


def game_and_format(scores):
    """Keep exact wins separate from recovery under the published spaces diagnostic."""
    import rule_sequence_games as games

    source = read(t.marker(d.ORIGINAL, "reserve"))
    original = scores[d.ORIGINAL]["unaided"]
    qs = t.L.fresh()
    lines = []
    for k, stats in scores.items():
        doc = read(t.marker(k, "reserve"))
        strict, spaced = games.match(doc["games"], t.L.layouts())
        lost_games = [
            i for i, x in enumerate(source["games"]) if x["correct"] and i not in strict
        ]
        lost = original - stats["unaided"]
        cases = [
            i
            for i, r in enumerate(doc["rows"])
            if r["uid"].rsplit("-", 1)[0] in lost and not r["correct"]
        ]
        if {qs[i].uid.rsplit("-", 1)[0] for i in cases} != lost:
            raise ValueError("Unmatched reasoning pairs")
        calls = [x for _, batch in doc["calls"] for x in batch]

        def normalized(s):
            s = s.casefold().replace(" ", "")
            return str(int(s)) if s.isascii() and s.isdigit() else s

        lines.append(
            row(
                k,
                len(strict),
                len(spaced),
                len(lost_games),
                len(spaced.intersection(lost_games)),
                len(lost),
                len(cases),
                sum(doc["rows"][i]["done"] for i in cases),
                sum(
                    normalized(doc["rows"][i]["pred"]) == normalized(qs[i].answer)
                    for i in cases
                ),
                sum(calls[i][1] == "limit" for i in cases),
                sum(x[0] for x in calls),
            )
        )
    return [
        "### Which failures were just spaces in the final answer?",
        "",
        "These comparisons use the student answer window without the tool adapter. The strict game score requires two valid tests and exactly three letters in order. Spaces allows ordinary spaces between those same letters. Saved counts lost game wins explained by spaces. The pair columns refer only to unaided pairs the organized student solved. Wrong counts individual failed replies in lost pairs. Normalized counts replies recoverable by removing spaces and ignoring leading zeroes in unsigned integers. Limit means the answer window opened when the work allowance ran out. Tokens include all questions and game turns. The official scores stay unchanged.",
        "",
        "| File | Strict /24 | Spaces /24 | Games lost | Saved | Pairs lost | Wrong | Finished | Normalized | Limit | Tokens |",
        "|---|" + "---:|" * 10,
        *lines,
        "",
    ]


def calibration():
    """Report a post hoc binary offset and separate full-generation controls."""
    import dense_bias as bias
    import dense_report as r

    if not f.REPLAY.is_file():
        return []
    offset = bias.learned()
    sources = f.validate()
    examples = v.data.checked()
    original = read(v.marker("fit"))["values"][0][1]
    lines = [
        "### Would a single change to the verdict threshold suffice?",
        "",
        f"After seeing the second set we checked a simpler explanation for the gains. On the first set only, choose a nonnegative addition to the NO logit for the uniformly compressed model. Maximize reversal pairs, breaking ties by individual accuracy and then the smallest offset. The selected value is {offset:.4f}. In these diagnostics every unmodified first choice was either YES or NO. Ordered counts pairs where the YES minus NO margin is higher in the case requiring YES. A constant offset cannot change that ordering.",
        "",
        "| Set and file | NO offset | YES choices /64 | Correct /64 | Reversal pairs /32 | Ordered /32 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, raw, shift in [
        ("Fit uniform", original, 0.0),
        ("Fit uniform", original, offset),
        *((f"Held {k}", values, 0.0) for k, values in sources.items()),
        ("Held uniform", sources[d.PACKED], offset),
    ]:
        pairs, correct, ordered, positive = bias.counts(
            raw, examples[int(label.startswith("Held"))], shift
        )
        lines.append(row(label, f"{shift:.4f}", positive, correct, pairs, ordered))
    lines.append("")
    if not bias.marker(bias.ORDER[0]).is_file():
        return lines
    refs = r.teacher()
    base = t.checked(d.PACKED, "tools")
    lines.extend(
        [
            "For autonomous generation we apply the same offset at every token of every request and answer, even before retrieval. We verify the server setting on each response. The zero control reloads the same file and must repeat the original actions exactly. Gains and losses compare against uniform compression with the same adapter. Missed counts successes of the 120B teacher at the indicated budget. All student runs allow 24 tokens per action. Offset adds the learned value to NO. Lower-yes subtracts the same amount from YES. Both change the YES minus NO margin equally on identical inputs. Lower-yes keeps NO unchanged relative to tool tokens. Each reset tests the preceding token at zero offset.",
            "",
            "| File | Search /192 | Gained | Lost | Missed 24 | Missed 768 | Read /48 | Lost readings | Failed first | Failed later | Extra calls | Invalid | Wrong answer or citation | Seconds | MiB |",
            "|---|" + "---:|" * 14,
        ]
    )
    for k in (d.PACKED, *bias.ORDER, *bias.LOWER):
        if k == d.PACKED:
            doc = read(t.marker(k, "tools"))
            values = base
        else:
            if not bias.marker(k).is_file():
                continue
            doc = read(bias.marker(k))
            values = bias.checked(k)
        solved = values["search"]
        data = doc["data"]
        errors = list(r.diagnostic(data, solved).values())
        if len(solved) + sum(errors.count(category) for category in r.FAIL) != 192:
            raise ValueError("Missing search errors")
        lines.append(
            row(
                k,
                len(solved),
                len(solved - base["search"]),
                len(base["search"] - solved),
                *(len(x["search"] - solved) for x in refs),
                len(values["reading"]),
                len(base["reading"] - values["reading"]),
                errors.count("first"),
                errors.count("later"),
                errors.count("extra"),
                errors.count("invalid"),
                errors.count("answer"),
                f"{sum(data[q]['seconds'] for q in ('first', 'second')):.1f}",
                f"{sum(data['buffers'].values()):,.2f}",
            )
        )
    return [*lines, ""]
