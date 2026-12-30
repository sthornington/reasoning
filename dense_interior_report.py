"""Verified aggregate results for the interior teacher intervention and its transfer."""

import random
from statistics import mean

import dense_interior_fit as f
from followups import row

t, s = f.t, f.t.s


def stats(items, values, ix):
    if len(items) != len(values) or len(ix) % 4 or not ix:
        raise ValueError("Incomplete comparisons")
    yes = [a >= 0 for a in values]
    hit = {i for i in ix if items[i].yes == yes[i]}
    margin = mean(values[i] * (1 if items[i].yes else -1) for i in ix)
    groups = {i // 4 for i in ix[::4] if set(range(i, i + 4)) <= hit}
    changed = sum(yes[i] != yes[i + 2] for i in ix if i % 4 in (0, 1))
    return margin, hit, groups, changed


def noise(items, runs):
    a, b = runs
    pairs = [
        (a[s.REPLAY], b[s.REPLAY]),
        (a[s.OPEN], a[s.REPLAY]),
        (b[s.OPEN], b[s.REPLAY]),
    ]

    def signed(x):
        return stats(items, x, range(len(items)))[0]

    return [s.drift(x, y) for x, y in pairs], max(
        abs(signed(x) - signed(y)) for x, y in pairs
    )


def criteria(drop, limit):
    good = drop[t.CORE] > max(drop[t.RANDOM], limit)
    majority = good and drop[t.WHOLE] > limit and drop[t.CORE] >= 0.5 * drop[t.WHOLE]
    solo = drop[t.SOLO] > max(drop[t.PLACEBO], limit)
    return good, majority, solo


def averaged(runs):
    return {
        k: [(x + y) / 2 for x, y in zip(runs[0][k], runs[1][k], strict=True)]
        for k in t.ORDER
    }


def decisions(items, split, results):
    lines = []
    for k, values in results.items():
        for domain in ("all", *t.c.DOMAINS):
            if domain != "all" and k not in (s.OPEN, t.CORE, t.SOLO):
                continue
            ix = [i for i, q in enumerate(items) if domain in ("all", q.domain)]
            before, prior, _, _ = stats(items, results[s.OPEN], ix)
            score, hit, groups, changes = stats(items, values, ix)
            lines.append(
                row(
                    k,
                    domain,
                    len(ix),
                    f"{score:.4f}",
                    f"{before - score:.4f}",
                    len(hit),
                    len(hit - prior),
                    len(prior - hit),
                    len(groups),
                    changes if split == t.NULL else "—",
                )
            )
    return lines


def intervals(items, a, b):
    """Compare paired scores and hit rates resampling intact quartets within domain."""
    n = len(items)
    if not n or n % 4 or len(a) != n or len(b) != n:
        raise ValueError("Missing comparison")
    strata = {}
    for j in range(0, n, 4):
        group = items[j : j + 4]
        if len({q.domain for q in group}) != 1:
            raise ValueError("Mixed group")
        ix = range(j, j + 4)
        diff = sum((a[i] - b[i]) * (1 if items[i].yes else -1) for i in ix)
        hits = sum(
            int((a[i] >= 0) == items[i].yes) - int((b[i] >= 0) == items[i].yes)
            for i in ix
        )
        strata.setdefault(group[0].domain, []).append((diff, hits))
    draws = [[], []]
    rng = random.Random(374311)
    for _ in range(4000):
        score = correct = 0
        for values in strata.values():
            for x, y in rng.choices(values, k=len(values)):
                score += x
                correct += y
        draws[0].append(score / n)
        draws[1].append(correct)

    def bounds(sample):
        ordered = sorted(sample)
        return ordered[99], ordered[3900]

    return bounds(draws[0]), bounds(draws[1])


def interval_row(split, label, items, a, b):
    ix = range(len(items))
    x, hits, _, _ = stats(items, a, ix)
    y, other, _, _ = stats(items, b, ix)
    (lo, hi), (left, right) = intervals(items, a, b)
    return row(
        split,
        label,
        f"{x - y:.3f}",
        f"{lo:.3f} to {hi:.3f}",
        len(hits) - len(other),
        f"{left} to {right}",
    )


def uncertainty(records):
    return [
        "Exploratory paired differences below subtract the second condition from the first. Each 95% percentile interval uses 4,000 draws of whole quartets with replacement within each domain. The intervals describe variation across these questions. They exclude uncertainty across wording families, teacher restarts and model training runs.",
        "",
        "| Set | Comparison | Signed score | Interval | Correct count | Interval |",
        "|---|---|---:|---|---:|---|",
        *records,
        "",
    ]


def teacher(cases, cfg):
    lines = [
        "### What survives outside the final answer direction at block 66?",
        "",
        f"Eight directions fitted to 32 old calibration quartets captured {100 * t.frame_record()['share']:.2f}% of their total squared interaction length. Each is perpendicular to the final YES versus NO direction. The [intervention protocol](ACTIVATIONS.md#what-does-block-66-compute-outside-the-final-answer-direction) tests whether these directions also matter on new questions in the local 120B teacher. Fit is reserved for aligning the student. First and Second use separate new wordings. Irrelevant changes one detail that should have no effect.",
        "",
        "Whole removes the interaction of the two clues after block 66. Answer removes only its projection onto the final scoring direction. Eight removes the projection onto the fitted directions. Remainder removes what is left after those two projections. Each removal starts from the intact teacher. Permuted scrambles the eight-direction change without changing its length. Single removes the same eight directions from an individual state centered at the old calibration mean. Single-permuted scrambles that removal. Replay runs without hooks.",
        "",
        "The signed score favors the correct answer when positive. A positive drop means the intervention reduced it. Correct counts use the average of the two scores on each question. Gained and lost compare with intact. Groups require four correct answers. Flips count pairs that disagree when only the irrelevant detail changes. All results here are immediate two-option choices.",
        "",
    ]
    refs = {}
    gates = []
    comparisons = []
    for split, items in cases.items():
        if not t.marker(split).is_file():
            break
        data = t.checked(cfg, cases, split)
        runs = data["runs"]
        refs[split] = runs[0][s.REPLAY]
        disagreement, limit = noise(items, runs)
        if split != t.FIT:
            avg = averaged(runs)
            for control, arm in ((t.RANDOM, t.CORE), (t.PLACEBO, t.SOLO)):
                comparisons.append(
                    interval_row(
                        split, control + " minus " + arm, items, avg[control], avg[arm]
                    )
                )
        lines.extend(
            [
                f"**{split.capitalize()}** took {data['seconds']:.2f} seconds after startup. The two ordinary runs disagreed on {disagreement[0]} decisions. Capture versus ordinary differed on {disagreement[1]} and {disagreement[2]} decisions. The largest absolute change in the signed mean across these comparisons was {limit:.4f}.",
                "",
                "| Removal | Domain | N | Score | Drop | Right | Gained | Lost | Groups | Flips |",
                "|---|---|" + "---:|" * 8,
                *decisions(items, split, averaged(runs)),
                "",
                "Shares give the fractions of total squared interaction length. The other columns give signed score drops in each repeat. The three drops need not add up because 22 blocks still act on each changed state.",
                "",
                "| Repeat | Answer share | Eight share | Whole | Answer | Eight | Remainder | Permuted | Single | Single-permuted |",
                "|---|" + "---:|" * 9,
            ]
        )
        for j, (run, e) in enumerate(zip(runs, data["energy"], strict=True), 1):
            scores = {k: stats(items, v, range(len(items)))[0] for k, v in run.items()}
            drops = {k: scores[s.OPEN] - scores[k] for k in t.ARMS}
            lines.append(
                row(
                    j,
                    *[f"{100 * e[k] / e[t.WHOLE]:.3f}%" for k in (t.AXIS, t.CORE)],
                    *[f"{drops[k]:.4f}" for k in t.ARMS],
                )
            )
            if split in (t.A, t.B):
                gates.append(criteria(drops, limit))
        lines.append("")
    if len(gates) == 4:
        counts = [sum(g) for g in zip(*gates, strict=True)]
        lines.extend(
            [
                f"Across the four repeats on the two new styles, Eight beat its scramble and observed variation in {counts[0]} of four. It also reached half the whole drop with a whole drop above variation in {counts[1]} of four. Single beat its own scramble and variation in {counts[2]} of four. The protocol requires four of four for each claim. These repeated measurements use the same questions within each style.",
                "",
            ]
        )
    if comparisons:
        lines.extend(uncertainty(comparisons))
    return lines, refs


def student_panel(split, items, reference, scores):
    rows = []
    totals = {}
    for k, values in scores.items():
        for domain in ("all", *t.c.DOMAINS):
            if domain != "all" and (
                k not in (f.BASE, f.TRANSFER, f.SCORE) or split == t.FIT
            ):
                continue
            ix = [i for i, q in enumerate(items) if domain in ("all", q.domain)]
            _, base, _, _ = stats(items, scores[f.BASE], ix)
            _, teacher, complete, _ = stats(items, reference, ix)
            _, hits, groups, changes = stats(items, values, ix)
            rows.append(
                row(
                    k,
                    domain,
                    len(hits),
                    len(hits - base),
                    len(base - hits),
                    len(groups),
                    len(teacher & hits),
                    len(teacher - hits),
                    len(complete - groups),
                    changes if split == t.NULL else "—",
                )
            )
            if domain == "all":
                totals[k] = (len(hits), len(groups))
    return rows, totals


def gate(totals):
    for split in (t.A, t.B):
        scores = totals[split]
        correct, groups = scores[f.TRANSFER]
        if (
            correct
            <= max(
                scores[k][0] for k in (f.BASE, f.SCORE, f.SELF, f.SHUFFLE, f.REVERSE)
            )
            or groups < scores[f.BASE][1]
        ):
            return False
    return all(
        x >= y
        for x, y in zip(totals[t.NULL][f.TRANSFER], totals[t.NULL][f.BASE], strict=True)
    )


def student(cases, refs):
    if not f.marker(f.BASE).exists():
        return []
    if set(refs) != set(t.SPLITS):
        raise ValueError("Missing teacher reference")
    fit = f.checked()
    raw = {}
    costs = []
    for k in f.ORDER:
        if not f.marker(k).exists():
            break
        z = f.verified(k)
        raw[k] = [v[0] - v[1] for _, _, v in z["rows"]]
        meta = fit["files"].get(k)
        costs.append(
            row(
                k,
                meta["params"] if meta else 0,
                meta["bytes"] if meta else 0,
                f"{meta['error']:.5f}" if meta else "—",
                f"{meta['guard']:.6f}" if meta else "—",
                f"{z['seconds']:.2f}",
            )
        )
    lines = [
        "### Did the eight teacher directions help the compact student?",
        "",
        f"The [alignment](ACTIVATIONS.md#can-a-smaller-model-use-the-eight-directions-at-block-66) used only Fit to pair the teacher with the 2,324,855,808 parameter compact model. The cosine after aligning the whole training arrays was {fit['aligned']:.4f}. A single teacher score contrast predicted {100 * fit['score_share']:.2f}% of the squared length of the eight training coordinates. The mapped directions covered {100 * fit['self_share']:.2f}% of the student's own layer 20 interaction energy.",
        "",
        "Eight uses the teacher coordinates. Score uses their best linear prediction from the ordinary score contrast. Self uses the student interaction in the same directions. Shuffle reassigns teacher vectors to different questions in groups of four and changes signs. Reverse negates the intended update. Reopen requires exact replay of the original scores. All trials use one prompt at a time. Error is the relative training error in the predicted coordinates after rounding the input factor. Guard is the largest absolute response of that factor on protected states. Times include loading and 448 answers.",
        "",
        "| File | Added parameters | Added bytes | Error | Guard | Seconds |",
        "|---|" + "---:|" * 5,
        *costs,
        "",
        "Gains and losses compare with the compact student. Kept and missed compare against the teacher’s first ordinary pass. Missed groups count complete teacher successes the student lost. Flips count inconsistent answers to changes that should be irrelevant.",
        "",
    ]
    j = 0
    totals = {}
    for split, items in cases.items():
        n = len(items)
        rows, totals[split] = student_panel(
            split, items, refs[split], {k: v[j : j + n] for k, v in raw.items()}
        )
        j += n
        lines.extend(
            [
                f"| {split.capitalize()} | Domain | Right | Gained | Lost | Groups | Kept | Missed | Missed groups | Flips |",
                "|---|---|" + "---:|" * 8,
                *rows,
                "",
            ]
        )
    if f.RESET in raw:
        outcome = "passed" if gate(totals) else "failed"
        lines.extend(
            [
                f"The saved edit {outcome} the decision test across both new styles and the irrelevant-detail check. Restoring the original student reproduced all 448 scores. Tool performance and free responses require separate measurements.",
                "",
            ]
        )
        start = 0
        comparisons = []
        for split, items in cases.items():
            part = slice(start, start + len(items))
            start += len(items)
            if split != t.FIT:
                for k in (f.BASE, f.SCORE, f.SELF):
                    comparisons.append(
                        interval_row(
                            split,
                            "eight minus " + k,
                            items,
                            raw[f.TRANSFER][part],
                            raw[k][part],
                        )
                    )
        lines.extend(uncertainty(comparisons))
    return lines


def report():
    if not t.marker(t.FIT).is_file():
        return []
    cases = t.panels()
    lines, refs = teacher(cases, t.config(cases))
    return [*lines, *student(cases, refs)]


def direct():
    import dense_interior_direct as d

    if not d.DONE.is_file():
        return []
    data = d.measured()
    stats_by_panel = d.ready()["stats"]
    original, installed = (
        [z[0] - z[1] for _, _, z in f.verified(k)["rows"]] for k in (f.BASE, f.TRANSFER)
    )
    scores = {
        k: [r[j][2] - r[j][3] for r in data["rows"]]
        for j, k in enumerate(("captured", *d.ARMS))
    }
    scores["deployed"] = installed
    lines = [
        "### Could the student use the teacher’s signal when supplied directly?",
        "",
        "The [direct test](ACTIVATIONS.md#can-the-student-use-a-teacher-signal-if-we-supply-it-directly) uses the same alignment as the saved edit. Supplied adds the actual teacher interaction at the final prompt token of student layer 20. Negative reverses this change. Permuted shuffles coordinates. These three require a teacher and related questions. Predicted uses the two saved factors on one question at the last token. Deployed applies that adapter at every position in an independent run.",
        "",
        "Cosine compares the predicted and supplied changes across all positions measured in that panel. Scale is their length ratio. Gains and losses use the captured baseline for the interventions, and the original deployed baseline for the full adapter. The zero-patch check and per-question restoration must both reproduce the captured scores and internal states.",
        "",
    ]
    start = 0
    for split, items in t.panels().items():
        n = len(items)
        ix = range(n)
        section = slice(start, start + n)
        cosine, scale = stats_by_panel[split]
        changes = s.drift(original[section], scores["captured"][section])
        lines.extend(
            [
                f"**{split.capitalize()}** had cosine {cosine:.4f} and scale {scale:.4f}. The two unedited executions disagreed on {changes} decisions.",
                "",
                "| Method | Signed score | Change | Right | Gained | Lost | Groups | Irrelevant flips |",
                "|---|" + "---:|" * 7,
            ]
        )
        for k, values in scores.items():
            reference = original if k == "deployed" else scores["captured"]
            before, prior, _, _ = stats(items, reference[section], ix)
            value, hits, groups, flips = stats(items, values[section], ix)
            lines.append(
                row(
                    k,
                    f"{value:.4f}",
                    f"{value - before:+.4f}",
                    len(hits),
                    len(hits - prior),
                    len(prior - hits),
                    len(groups),
                    flips if split == t.NULL else "—",
                )
            )
        start += n
        lines.append("")
    return lines
