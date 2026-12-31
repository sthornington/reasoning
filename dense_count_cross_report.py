"""Verified aggregate results. The fresh teacher comparison is a separate study."""

from statistics import mean

import dense_count_exchange as swap
from followups import row
from rule_vote_head import buffers

trial = swap.trial
fit, x, p = trial.fit, trial.h.x, trial.p
START = "**Can the student use four inferred counts in one forward pass?**"


def score(rows, cases):
    if len(rows) != len(cases) or len(rows) % 8:
        raise ValueError("Expected complete questions")
    letters = [x.CODES[x.LETTERS.index(q["gold"])] for q, _ in cases]
    wins = [p.winner(z) for z in rows]
    right = [u == v for u, v in zip(letters, wins, strict=True)]
    return [
        sum(w in x.CODES for w in wins),
        sum(right),
        *(sum(all(right[j : j + n]) for j in range(0, len(rows), n)) for n in (2, 8)),
    ]


def guards(before, now, gold):
    reference = [p.winner(r) for r in before[-256:]]
    current = [p.winner(r) for r in now[-256:]]
    result = x.gain.tab.stats(reference, current, gold)
    return [sum(result[:3]), *result[3:7]]


def wins(scores, control):
    baseline = (trial.BEFORE, fit.DIRECT, fit.CYCLE, fit.SILENT)
    return control[0] == control[3] == 0 and all(
        scores[fit.COUNT][setname][i] > max(scores[k][setname][i] for k in baseline)
        for i in (2, 3)
        for setname in ("cross", "new")
    )


def report():
    if not trial.h.READY.exists():
        return []
    cases = trial.h.cases()
    probe = []
    physical = []
    extra = []
    swaps = []
    verdicts = []
    lengths = [len(ids) for ids in trial.h.checked()]
    gold = x.gain.tab.labels()[1]
    for a in trial.h.PARENTS:
        if not fit.marker(a).is_file():
            continue
        detail = fit.checked(a)
        for fold, (count, answer) in detail["screen"].items():
            probe.append(row(a, fold, *count, *answer))
        scores = {}
        checks = {}
        for m in trial.ORDER:
            if not trial.marker(a, m).is_file():
                continue
            doc = trial.checked(a, m)
            result = doc["rows"]
            if m == trial.BEFORE:
                reference = result
            checks[m] = guards(reference, result, gold)
            panels = {}
            for key, i, j in (("cross", 0, 384), ("new", 384, 768), ("fit", 768, 960)):
                panels[key] = score(result[i:j], cases[i:j])
            scores[m] = panels
            physical.append(
                row(a, m, panels["fit"][1], *panels["cross"], *panels["new"])
            )
            cfg = trial.config(a, m)
            log = trial.marker(a, m).with_suffix(".log").read_text(errors="replace")
            memory = sum(buffers(log).values())
            extra.append(
                row(
                    a,
                    m,
                    *checks[m],
                    cfg["parameters"],
                    cfg["bytes"],
                    f"{memory:,.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        if len(scores) == len(trial.ORDER):
            verdicts.append(
                a + (" passed." if wins(scores, checks[fit.COUNT]) else " failed.")
            )
        if swap.marker(a).exists():
            for key, (diff, opposite, distractor) in swap.checked(a)["summary"].items():
                swaps.append(row(a, key, diff, *opposite, *distractor))
    if not probe:
        return []
    result = [
        START
        + " [Twelve existing feed-forward channels](ACTIVATIONS.md#can-twelve-channel-edits-make-the-student-use-four-inferred-counts). Each letter has one score. In the development screen, fit on even letter permutations and predict odd ones and vice versa. Repeat by holding out each order. The latter changes both the order of the earlier statements and the order within the last list. The screen uses continuous scores restricted to four letters. It cannot establish deployed performance.",
        "",
        "| File | Held out | Count /384 | Pairs /192 | Groups /48 | Direct /384 | Pairs /192 | Groups /48 |",
        "|---|---|" + "---:|" * 6,
        *probe,
        "",
        f"The independent inputs average {mean(lengths):.1f} tokens per question with no auxiliary prompts. Cross recombines the two orders. New changes the earlier relations and descriptions. Each panel has 48 groups of eight. A complete pair requires both answers after reversing a single word. The logic edit uses synthetic counts. The 120B comparison above uses different questions and a reasoning allowance.",
        "",
    ]
    if not physical:
        return [
            *result,
            "The adapters passed storage checks. Native choice measurements are pending.",
            "",
        ]
    result.extend(
        [
            "Native first tokens over the whole vocabulary. Fit reports the first 192 fitting questions. Letters counts winners in A through D. Count uses a quadratic penalty on the inferred count error, Answer directly predicts the four answer indicators. Cycle sends count contributions to a different letter. Cut removes the selected channels. Restore reloads the original adapter.",
            "",
            "| File | Edit | Fit /192 | Cross letters | Right /384 | Pairs /192 | Groups /48 | New letters | Right /384 | Pairs /192 | Groups /48 |",
            "|---|---|" + "---:|" * 9,
            *physical,
            "",
            "Changes compare the same 256 earlier prefixes with the unmodified file. Tool actions are first tokens. Time includes model loading, 1,216 independent first-token probes and 13 replay checks, with full residual recording. These timings are diagnostic. Storage counts every adapter entry including padding. MiB sums named model, cache, adapter, compute and output buffers once per location at context 512. It does not measure peak resident memory.",
            "",
            "| File | Edit | Reasoning changes /192 | Tool changes /64 | Tool right | Lost | Gained | Parameters | Bytes | MiB | Seconds |",
            "|---|---|" + "---:|" * 9,
            *extra,
            "",
            "Pass requires more correct pairs and groups than every control on both new panels, no lost correct tool actions, no changed reasoning winners and exact rollback. "
            + (" ".join(verdicts) if verdicts else "Pending complete comparison."),
            "",
        ]
    )
    if swaps:
        result.extend(
            [
                "Only the eight count products move. Baseline differences count changed winners when recording the products. Opposite changes the inclusion word, Distractor exchanges only a distractor. Eligible requires a correct choice on both donor and recipient before the swap. Follow counts matching the donor's correct answer among eligible cases. Changed and Target count all 384 choices, including cases that started wrong. Identity and removal replays must agree.",
                "",
                "| File | Panel | Baseline differences | Opposite eligible | Follow | Changed | Target | Distractor eligible | Follow | Changed | Target |",
                "|---|---|" + "---:|" * 9,
                *swaps,
                "",
            ]
        )
    return result
