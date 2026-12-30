"""Publish only aggregates from verified teacher, intervention and native trials."""

from collections import defaultdict

import dense_parallel_report as parallel
import dense_partial_probe as d
import dense_partial_trial as trial
from followups import row

t, z = d.t, d.z
TITLE = "### Can the student reuse a partial deduction?"


def recall(qs):
    fit = {(q.group, q.prefix, q.suffix): q.answer for q in qs if q.split == "fit"}
    repeat = [
        fit[q.group, q.prefix, q.suffix] == q.answer for q in qs if q.split == "endings"
    ]
    if len(fit) != t.N or len(repeat) != 48:
        raise ValueError("Missing endings")
    return sum(repeat)


def groups(qs, hits):
    sets = defaultdict(list)
    for q, ok in zip(qs, hits, strict=True):
        if type(ok) is not bool:
            raise ValueError("Unknown outcome")
        sets[q.split, q.group].append(ok)
    out = {}
    for split, n in t.gen.SPLITS.items():
        width = 2 if split == "negation" else 6
        batches = {g: v for (s, g), v in sets.items() if s == split}
        if len(batches) * width != n or any(len(v) != width for v in batches.values()):
            raise ValueError("Invalid partition")
        out[split] = (
            {
                i
                for i, (q, h) in enumerate(zip(qs, hits, strict=True))
                if q.split == split and h
            },
            {g for g, v in batches.items() if all(v)},
        )
    return out


def changes(gold, base, test):
    old = gold & base
    new = gold & test
    return len(new), len(gold - new), len(new - old), len(old - new)


def native(panel, reference, arms):
    resources = []
    totals = []
    comparisons = []
    scores = {}
    for arm in arms:
        if not trial.marker(arm).exists():
            continue
        cfg, hits, data = trial.checked(arm, panel)
        diff = sum(bool(i) for i in data[trial.b.CHANGED]["divergence"])
        params = trial.b.t.c.d.PARAMS + trial.b.t.t.fit.count(t.K)
        for mode in trial.p.ORDERS:
            resources.append(
                row(
                    arm,
                    mode,
                    diff,
                    f"{params:,}",
                    f"{cfg['bytes']:,}",
                    *parallel.cost(data[mode]),
                )
            )
        scores[arm] = groups(panel[0], hits)
        for split, (items, complete) in scores[arm].items():
            totals.append(row(arm, split, len(items), len(complete)))
    if not scores:
        return []
    for arm, result in scores.items():
        for baseline in dict.fromkeys((z.START, z.SELF, z.WRONG, z.ORACLE)):
            if baseline not in scores or (baseline != z.START and arm != z.SWAP):
                continue
            for split in t.gen.SPLITS:
                for i, unit in enumerate(("answers", "groups")):
                    comparisons.append(
                        row(
                            arm,
                            baseline,
                            split,
                            unit,
                            *changes(
                                reference[split][i],
                                scores[baseline][split][i],
                                result[split][i],
                            ),
                        )
                    )
    return [
        "The exported students generated their own work and answers with a reserved final answer within 768 tokens. Each problem used its own prompt. No donor, learned axes or solver were present. An answer must be correct in both orders to count. Entries for fit describe training performance only.",
        "",
        "| File | Split | Answers | Complete groups |",
        "|---|---|---:|---:|",
        *totals,
        "",
        "Kept and missing refer to the teacher's successes. Gains and losses compare the same teacher successes with the indicated baseline. Compare swap to each available control separately.",
        "",
        "| File | Baseline | Split | Unit | Kept | Missing | Gained | Lost |",
        "|---|---|---|---|---:|---:|---:|---:|",
        *comparisons,
        "",
        "Path changes compare all 224 generations between the two request orders. Buffer memory is the sum of reported allocations. Time sums batch durations. The stored adapter is included.",
        "",
        "| File | Order | Changed paths | Parameters | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *resources,
        "",
    ]


def causal(data):
    details, summary = [], []
    for arm, layouts in data.items():
        for split in d.SPLITS:
            categories = layouts[split]
            summary.append(row(arm, split, "yes" if d.verdict(categories) else "no"))
            for category in d.CATEGORIES:
                for policy, (solved, won, lost, nll) in zip(
                    d.POLICIES, d.counts(categories[category]), strict=True
                ):
                    details.append(
                        row(
                            arm,
                            split,
                            category,
                            policy,
                            solved,
                            won,
                            lost,
                            f"{nll:.4f}",
                        )
                    )
    return [
        "The diagnostic closes the work field immediately. It checks whether every next token of the recombined answer including the stop token wins on its correct prefix. The target changes only for change. Stable uses a different ending with the same winner. Equivalent exchanges different clues with equal partial counts. The overlapping 32 directed exchanges per category come from eight groups. Dual uses the subspace learned by swap. Each fitted file uses its own.",
        "",
        "A pass requires more exact change targets after projection than with either intact states or equal-length random shifts, and zero lost successes in both control categories. This measures an induced computation under intervention. The independent test uses normal generation.",
        "",
        "| File | Split | Passed |",
        "|---|---|---|",
        *summary,
        "",
        "| File | Split | Exchange | Intervention | Exact /32 | Gains | Losses | Mean answer loss in nats |",
        "|---|---|---|---|---:|---:|---:|---:|",
        *details,
        "",
    ]


def report():
    if not t.INPUTS.exists():
        return []
    panel = t.study()
    qs = panel[0]
    lines = [
        TITLE,
        "",
        "This test isolates the effect of reading the first two clues in a four-clue problem. On one ending a change of one name alters the answer. On another the same change leaves the answer alone. A third prefix preserves the original partial truth counts with different clues. A full group requires all six correct. Negation uses two questions per group.",
        "",
        f"Only 96 fitting questions are eligible for training. On the 48 familiar prefixes with new endings, {recall(qs)} correct answers repeat the fitting answer in the corresponding position. Treat those results as a familiarity check. The stronger tests use 48 questions with new prefix structures and 32 ordinary negation questions.",
        "",
    ]
    if z.SMOKE.exists():
        z.fitted(z.SMOKE, True)
        lines += [
            "One preliminary update on fitting examples verified gradients, export, reload and restoration. This check used enumerated labels and did not evaluate transfer.",
            "",
        ]
    if not t.TEACHER.exists():
        return lines + ["The independent 120B comparison is pending.", ""]
    reference = groups(qs, t.teacher(panel))
    lines += [
        "The teacher answered whole problems with up to 768 tokens per question. Only finished answers that agree with an independent enumeration count.",
        "",
        "| Split | Questions | Correct | Groups | Complete |",
        "|---|---:|---:|---:|---:|",
        *(
            row(
                s,
                n,
                len(reference[s][0]),
                n // (2 if s == "negation" else 6),
                len(reference[s][1]),
            )
            for s, n in t.gen.SPLITS.items()
        ),
        "",
    ]
    arms = [z.START]
    if z.READY.exists():
        fit = z.fitted()
        arms.extend(k for k in z.ARMS if k in fit["files"])
        lines += [
            f"Each trained file began at Dual and used the same 32 updates, rehearsal and rank-four adapter size of {z.adapter(z.START).stat().st_size:,} bytes. The teacher supplied {fit['verified']} verified fitting answers. During training swap projects a donor state after block 12 into eight dimensions. The donor has the opposite ending and its own complete answer would be wrong. Self keeps the recipient prefix. Mismatch reverses the donor assignment while retaining swap's targets.",
            "",
            (
                "Solver uses all enumerated fitting labels. Any difference can also reflect the number of labels."
                if z.ORACLE in arms
                else "The teacher and enumeration verified exactly the same fitting labels. A separate solver run would be identical. A gain could not be attributed specifically to the teacher."
            ),
            "",
        ]
    if d.DONE.exists():
        lines.extend(causal(d.checked()))
    return [*lines, *native(panel, reference, arms)]
