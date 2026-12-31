"""Compare calibration positions, causal residual exchanges, and independent decisions."""

from statistics import mean

import dense_scale_cut_report as earlier
import dense_scale_location_trial as trial
import dense_scale_tail as tail
from dense_channel_report import table
from followups import row

b, q = trial.d, trial.prior
u, c, j = b.u, b.c, b.j
z = u.z
START = "**Can earlier positions carry decisions at the same 2.28B budget?**"


def labels():
    samples = tail.requests()[: tail.N]
    ids = z.r.origin.inputs()[z.s.TEST]
    qs = z.s.study()[z.s.TEST]
    vocab = dict(zip(z.d.a.f.VOCAB, z.d.a.f.TOKENS, strict=True))
    gold = {tuple(seq): vocab[x.answer] for x, seq in zip(qs, ids, strict=True)}
    gold.update({tuple(x): y for x, y in u.f.steps.d.checked()[u.f.HISTORY :]})
    goals = [gold[tuple(seq)] for seq in samples]
    if any(
        v == goals[i ^ 1] or v not in c.trace.x.TARGETS for i, v in enumerate(goals)
    ):
        raise ValueError("No intended switch")
    return goals


def summarize(rows, goals, reference, arm):
    scores = [x[arm] for x in rows]
    if len(goals) % 2 or len(scores) != len(reference) or len(scores) != len(goals):
        raise ValueError("Missing pair")
    tokens = c.trace.x.TARGETS
    picked = list(map(c.trace.winner, scores))
    correct = [v == t for v, t in zip(picked, goals, strict=True)]
    base = [c.trace.winner(r["base"]) for r in reference]
    margins = [
        v[tokens.index(goals[i])] - v[tokens.index(goals[i ^ 1])]
        for i, v in enumerate(scores)
    ]
    return [
        sum(v == r for v, r in zip(picked, base, strict=True)),
        sum(correct),
        sum(a and b for a, b in zip(correct[::2], correct[1::2], strict=True)),
        mean(margins),
    ]


def reversals(data, targets, arm):
    totals = [0, 0, 0]
    for i in range(48, 96):
        a, b = targets[i], targets[i + 48]
        k = 0 if i % 2 == 0 else 1 if i % 4 == 1 else 2
        tokens = c.trace.x.TARGETS
        if (a, b) != [
            (tokens[6], tokens[6]),
            (tokens[7], tokens[7]),
            (tokens[5], tokens[4]),
        ][k]:
            raise ValueError("Unexpected instruction label")
        totals[k] += int(
            c.trace.winner(data[i][arm]) == a and c.trace.winner(data[i + 48][arm]) == b
        )
    return totals


def exchanges():
    if not tail.marker(tail.REFERENCE).is_file():
        return []
    ref = tail.checked(tail.REFERENCE, verify=True)["rows"]
    targets = labels()
    stats = []
    effects = []
    balanced = []
    overlaps = []
    for m in tail.FILES[1:]:
        if not tail.marker(m).is_file():
            continue
        data = tail.checked(m, verify=True)["rows"]
        hits = {
            a: {
                i
                for i in range(51, 96, 4)
                if all(c.trace.winner(data[k][a]) == targets[k] for k in (i, i + 48))
            }
            for a in ("last", "other-last", "full")
        }
        for a in ("other-last", "full"):
            old, new = hits[a], hits["last"]
            overlaps.append(
                row(
                    m,
                    a,
                    len(old),
                    len(new),
                    len(old & new),
                    len(new - old),
                    len(old - new),
                )
            )
        for a in tail.ORDER:
            if a not in ("self", "reset"):
                balanced.append(row(m, a, *reversals(data, targets, a)))
        for i, task in enumerate(("questions", "evidence", "reverse")):
            ix = slice(48 * i, 48 * (i + 1))
            measures = {}
            for a in tail.ORDER:
                vals = summarize(data[ix], targets[ix], ref[ix], a)
                measures[a] = vals
                if a not in ("self", "reset"):
                    stats.append(row(m, task, a, *vals[:3], f"{vals[-1]:.4f}"))

            def delta(k, key, other, measures=measures):
                return measures[key][k] - measures[other][k]

            def interaction(k, delta=delta):
                return delta(k, "full", "early") - delta(k, "last", "base")

            effects.append(
                row(
                    m,
                    task,
                    delta(1, "early", "base"),
                    delta(1, "last", "base"),
                    interaction(1),
                    delta(1, "early", "other-early"),
                    delta(1, "last", "other-last"),
                    f"{delta(3, 'early', 'other-early'):.4f}",
                    f"{delta(3, 'last', 'other-last'):.4f}",
                    f"{interaction(3):.4f}",
                )
            )
    if not stats:
        return []
    return [
        "[Causal replay](ACTIVATIONS.md#can-replacing-earlier-tokens-restore-the-decision-after-pruning) after layer 22. Early replaces all positions before the final prompt token. Last replaces that token alone. Full uses both. Other uses the opposite premise at the indicated positions. Opposite replaces both from the other premise. Every full replacement reproduced the donor's final vector and scores. Self replacement and rollback reproduced the recipient.",
        "",
        "Each task has 48 prompts. Same counts first tokens matching the uncut padded control. Right counts correct first tokens. Pairs counts both sides correct out of 24. Margin compares the requested token with its opposite. A correct opening here gives no credit for a complete search.",
        "",
        *table("File/Task/Donor/Same/Right/Pairs/Margin", stats, 3),
        "Evidence uses the original held instructions. Reverse flips them on the same histories. All supplied examples in Evidence require NO, and those in Reverse require YES. The [paired check](ACTIVATIONS.md#balance-the-decision-after-supplying-the-missing-card) below requires both instructions correct on each of 24 database choices, twelve web choices and twelve opposite verdicts.",
        "",
        *table("File/Donor/Database/Web/Verdict", balanced, 2),
        "On the twelve verdict pairs, compare matched final-token replacement against each reference on the exact same exhibits.",
        "",
        *table("File/Reference/Before/Last/Both/Gained/Lost", overlaps, 2),
        "Early and Last show changes in correct first tokens relative to the recipient. Interaction is the full change minus both partial changes. The two Specific columns subtract the opposite donor from the matched donor. The last three columns repeat the donor contrasts and interaction for mean margins.",
        "",
        *table(
            "File/Task/Early/Last/Interaction/Specific early/Specific last/Early margin/Last margin/Interaction margin",
            effects,
            2,
        ),
    ]


def diagnostics():
    if not u.TEST.is_file():
        return []
    data = u.tested()
    local = []
    for m in u.BENCH:
        for i, task in enumerate(u.TASKS):
            means = [mean(v[m][i][k] for v in data) for k in range(10)]
            local.append(row(m, task, *(f"{v:.5f}" for v in means)))
    return [
        "Relative squared errors averaged over 23 feed-forward layers on reserved CPU states. Six columns show individual positions. Four show the response to a premise change at positions where the inputs can differ. Cut and Fit reuse the previous selection without and with its original scale correction.",
        "",
        *table(
            "File/Task/First/Shared/Change/Later/Penultimate/Final/Diff change/Diff later/Diff penultimate/Diff final",
            local,
            2,
        ),
    ]


def exports():
    if not b.READY.is_file():
        return []
    doc = b.checked(verify=True)
    rows = u.checked()
    result = []
    for m in b.ARMS:
        v = doc["refs"][m]
        changes = sum(len(set(x[m]["keep"]) - set(x[u.LAST]["keep"])) for x in rows)
        result.append(
            row(
                m,
                v["parameters"],
                v["bytes"],
                changes,
                doc["changed"][m],
                sum(x[m]["limit"] for x in rows),
            )
        )
    prev = j.d.previous.isolate(earlier)
    prev.trial = trial
    prev.d = b
    return [
        "Replaced counts new surviving groups relative to the previous mask. Changed counts modified block scales. Limit counts fitted corrections reaching the bound. Padded and Pair below are the uncut controls. All four cuts use the padded adapter with the appropriate slice. Their gains and losses are measured against Padded.",
        "",
        *table("File/Parameters/Bytes/Replaced/Changed/Limit", result, 1),
        *prev.comparisons(),
        *prev.tools(),
    ]


def report():
    content = diagnostics() + exports() + exchanges()
    if not content:
        return []
    return [
        START
        + " [Protocol](ACTIVATIONS.md#can-a-fit-that-sees-the-premise-token-keep-a-decision-at-228b). All new fits use 24 comparison pairs and 24 evidence pairs. Last sees only the final position. Matched adds five earlier positions. Shuffled reassigns the second state in each contrast while retaining the same individual states. Reselect uses the matched objective to choose groups again.",
        "",
        *content,
    ]
