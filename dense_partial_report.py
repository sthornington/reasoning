"""Publish only aggregates from verified teacher, intervention and native trials."""

from collections import defaultdict

import dense_parallel_report as parallel
import dense_partial_probe as d
import dense_partial_trial as trial
from followups import row
from width_study import read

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


def contrasts(qs, predictions):
    """A and B differ by one name. A and C have the same partial counts."""
    if len(qs) != len(predictions) or len(qs) % 6:
        raise ValueError("Whole six-question groups required")
    choices = []
    for case, value in zip(qs, predictions, strict=True):
        names = (
            case.prompt.split(" holds a key.", 1)[0]
            .removeprefix("One of ")
            .casefold()
            .split(", ")
        )
        if len(set(names)) != 4 or case.answer.casefold() not in names:
            raise ValueError("Unrecognized candidates")
        choices.append(value if value in names else None)
    result = []
    for label, links, expect in (
        ("Change", ((0, 1),), True),
        ("Stable", ((3, 4),), False),
        ("Equivalent", ((0, 2), (3, 5)), False),
    ):
        valid = changed = correct = 0
        for i in range(0, len(qs), 6):
            for a, b in links:
                j, k = i + a, i + b
                if (qs[j].answer != qs[k].answer) != expect or qs[j].group != qs[
                    k
                ].group:
                    raise ValueError("Bad comparison")
                if choices[j] and choices[k]:
                    valid += 1
                    changed += choices[j] != choices[k]
                    correct += all(
                        choices[p] == qs[p].answer.casefold() for p in (j, k)
                    )
        result.append((label, len(qs) // 6 * len(links), valid, changed, correct))
    return result


def availability(arm, qs, responses):
    a, b = [], []
    if len(qs) != len(responses):
        raise ValueError("Missing responses")
    for split in t.gen.SPLITS:
        ids = [j for j, item in enumerate(qs) if item.split == split]
        items = [responses[j] for j in ids]
        if any(
            (qs[j].uid if arm == "120B" else trial.prompt(qs[j]).uid) != responses[j][0]
            for j in ids
        ):
            raise ValueError("Changed order")
        a.append(
            row(
                arm,
                split,
                len(ids),
                sum(r[1] for r in items),
                sum(r[2] for r in items),
                f"{sum(r[3] for r in items) / len(ids):.1f}",
            )
        )
        if split != "negation":
            part = [qs[j] for j in ids]
            choices = [r[4].strip().casefold() if r[1] else "" for r in items]
            b.extend(row(arm, split, *v) for v in contrasts(part, choices))
    return a, b


def held_summary(reference, scores, replies):
    def combine(result):
        return set().union(*(v[0] for k, v in result.items() if k != "fit"))

    teacher = combine(reference)
    base = combine(scores[z.START])
    output = []
    for key, cases in scores.items():
        solved = combine(cases)
        held = replies[key][t.N :]
        if len(held) != 128 or any(j < t.N for j in teacher | solved):
            raise ValueError("Training data in held summary")
        output.append(
            row(
                key,
                len(solved),
                len(teacher),
                *changes(teacher, base, solved),
                sum(r[2] for r in held),
                f"{sum(r[3] for r in held):,}",
            )
        )
    return output


def native(panel, reference, arms):
    resources = []
    totals = []
    comparisons = []
    scores = {}
    records = {}
    availability_rows, pair_rows = [], []
    for arm in arms:
        if not trial.marker(arm).exists():
            continue
        cfg, hits, data = trial.checked(arm, panel)
        first = data[trial.b.FIRST]
        stops = [v for _, batch in first["calls"] for _, v in batch]
        replies = [
            (r["uid"], r["done"], v == "limit", r["length"], r["pred"])
            for r, v in zip(first["rows"], stops, strict=True)
        ]
        a, b = availability(arm, panel[0], replies)
        records[arm] = replies
        availability_rows.extend(a)
        pair_rows.extend(b)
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
    teacher = read(t.TEACHER)["data"]["rows"]
    a, b = availability(
        "120B",
        panel[0],
        [(uid, done, n == 768, n, text) for uid, text, n, done in teacher],
    )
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
        "These totals cover the 128 questions withheld from this fit. Gains and losses compare with Dual on the teacher's successes only. Forced and Tokens use the first order. Forced counts questions where the controller ended the work field to reserve time for the answer.",
        "",
        "| File | Correct | Teacher | Kept | Missing | Gained | Lost | Forced | Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *held_summary(reference, scores, records),
        "",
        "Kept and missing refer to the teacher's successes. Gains and losses compare the same teacher successes with the indicated baseline. Compare swap to each available control separately.",
        "",
        "| File | Baseline | Split | Unit | Kept | Missing | Gained | Lost |",
        "|---|---|---|---|---:|---:|---:|---:|",
        *comparisons,
        "",
        "In the first order, Limit counts teacher responses that used all 768 tokens and student responses whose work was stopped to reserve room for an answer. The two policies differ. Finished counts completed responses regardless of correctness. The last column is the mean number of generated tokens per question.",
        "",
        "| File | Split | Questions | Finished | Limit | Mean tokens |",
        "|---|---|---:|---:|---:|---:|",
        *a,
        *availability_rows,
        "",
        "For each six-question group, the same one-name change requires a new answer for one ending (Change) and the same answer for the other (Stable). Equivalent compares the two openings with identical counts on both endings. Changed counts different choices among pairs of legal names in the first order. The pairs share questions. Both correct requires two right answers.",
        "",
        "| File | Split | Type | Pairs | Legal pairs | Changed | Both correct |",
        "|---|---|---|---:|---:|---:|---:|",
        *b,
        *pair_rows,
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
