"""Pair the full run with forced readouts, keeping the same cases across lengths."""

from followups import row
from matched_width import FMT
from portable_reasoning import checked as original
from portable_reasoning import destination
from width_study import read
from work_curve import STEPS, candidates, checked, groups


def cases(available, step):
    return [
        (a.uid, b.uid) for pairs in groups(available, step).values() for a, b in pairs
    ]


def measures(index, pairs, step, arm):
    eligible = [(a, b) for a, b in pairs if (step, a, arm) in index]
    ids = {uid for pair in eligible for uid in pair}

    def at(i):
        return index[step, i, arm]

    def successes(key):
        return {uid for uid in ids if at(uid)[0] == key}

    def both(s):
        return {(a, b) for a, b in eligible if a in s and b in s}

    right, mate = successes("right"), successes("mate")
    return {
        "ids": ids,
        "pairs": both(right),
        "right": right,
        "mate": mate,
        "both_mate": both(mate),
        "cut": successes("cut"),
        "same": {uid for uid in ids if at(uid)[1]},
    }


def summarize(title, data, index, control):
    control_right = {r["uid"] for r in control["rows"] if r["correct"]}
    timeouts = {r["uid"] for r in control["rows"] if not r["done"]}
    available = data["available"]
    strict = cases(available, STEPS[-1])
    fixed = []
    comparisons = []
    for step in STEPS:
        probe = measures(index, strict, step, "own")
        prev = measures(index, strict, 0, "own")
        natural = {p for p in strict if all(uid in control_right for uid in p)}
        fixed.append(
            row(
                title,
                step,
                len(strict),
                len(natural),
                len(probe["pairs"]),
                len(probe["pairs"] - prev["pairs"]),
                len(prev["pairs"] - probe["pairs"]),
                len(probe["right"]),
                len(probe["ids"] & timeouts),
                len(probe["right"] & timeouts),
                len(probe["cut"]),
            )
        )
        if step == 0:
            continue
        eligible = cases(available, step)
        base = measures(index, eligible, step, "own")
        for arm, label in (
            ("own", "Own"),
            ("swap", "Paired"),
            ("unrelated", "Other pair"),
        ):
            m = measures(index, eligible, step, arm)
            ids = m["ids"]
            comparisons.append(
                row(
                    title,
                    step,
                    label,
                    len(ids),
                    len(m["same"]) if arm != "own" else "–",
                    len(m["right"]),
                    len(m["pairs"]),
                    len(m["mate"]),
                    len(m["both_mate"]),
                    len(m["mate"] - base["mate"]),
                    len((base["mate"] & ids) - m["mate"]),
                    len(m["cut"]),
                )
            )
    return fixed, comparisons


def reversals(index, pairs, step):
    own = measures(index, pairs, step, "own")
    swap = measures(index, pairs, step, "swap")
    other = measures(index, pairs, step, "unrelated")
    distinct = (swap["ids"] & other["ids"]) - swap["same"] - other["same"]
    cohort = {p for p in pairs if set(p) <= distinct}
    correct = own["pairs"] & cohort
    moved = correct & swap["both_mate"]
    negative = correct & other["both_mate"]
    repeats = [
        index[step, i, arm][0] != index[step, i, "own"][0]
        for arm, test in (("swap", swap), ("unrelated", other))
        for i in test["same"]
    ]
    return (
        len(pairs),
        len(cohort),
        len(correct),
        len(moved),
        len(negative),
        len(moved & negative),
        len(repeats),
        sum(repeats),
    )


def strict_rows(title, data, index):
    from reasoning_guard_report import TITLES

    for step in STEPS[1:]:
        opened = groups(data["available"], step)
        yield row(
            title, step, "All", *reversals(index, cases(data["available"], step), step)
        )
        for skill, group in opened.items():
            pairs = [(a.uid, b.uid) for a, b in group]
            yield row(title, step, TITLES[skill], *reversals(index, pairs, step))


def report():
    fixed = []
    swaps = []
    strict = []
    for name, title in candidates().items():
        folder = destination(name, FMT, False)
        path = folder / "work-curve.json"
        if not path.is_file() or not (folder / "deliberating-complete.json").is_file():
            continue
        ctrl, info = original(name, FMT, "deliberating")
        panel = read(path)
        index = checked(panel, ctrl, info["spec"]["weights"]["sha256"])
        rows, comp = summarize(title, panel, index, ctrl)
        fixed.extend(rows)
        swaps.extend(comp)
        strict.extend(strict_rows(title, panel, index))
    if not fixed:
        return []
    return [
        "### When does the model have a usable answer?",
        "",
        "Each file gets the original long prompt. We [request a final answer](ACTIVATIONS.md#when-does-generated-work-change-the-answer) after zero, 96 or 384 working tokens, allowing 24 final tokens each time. For a given file all three rows use exactly the pairs still working on both questions at 384. This selection can differ by model. Natural counts pairs solved in the original 768-token run. Gained and Lost compare with the zero-work branch. The last four columns count individual questions. Recovered counts original timeouts answered correctly on replay. Cut counts new timeouts in the final field.",
        "",
        "| Model | Work | Eligible pairs | Natural | Solved | Gained | Lost | Right | Original cuts | Recovered | Cut |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *fixed,
        "",
        "### Does changing the working text move the answer?",
        "",
        "Keep the question fixed. For every pair still open at this length, use the model’s own work, the same length from its paired question or work from a different pair of the same skill. A skill needs two open pairs for the last control. Same counts unchanged prefixes. Right and Pairs score the recipient. Mate and Both count answers matching the opposite question individually and in both directions. New and Lost compare mate matches with own work on the same questions. The paired work may supply the answer or contradict the prompt. These are text interventions with extra computation. They cannot by themselves identify a weight or a deployable stopping rule.",
        "",
        "| Model | Work | Source | Questions | Same | Right | Pairs | Mate | Both | New | Lost | Cut |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *swaps,
        "",
        "### Can the paired work reverse two correct answers?",
        "",
        "Open counts pairs still generating both replies. Distinct requires both substitutes to change the working text on both questions. Start counts those distinct pairs answered correctly both ways with their own work. Reversed counts how many of these switched to the opposite answer in both directions when given the paired work. Control applies the same test with work from another pair. Shared counts successes on both tests. At right, Repeats counts individual substitutions that left the entire input identical. Changes counts those repeats with a different outcome category. These checks help distinguish effects of the text from changes in execution.",
        "",
        "| Model | Work | Skill | Open | Distinct | Start | Reversed | Control | Shared | Repeats | Changes |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *strict,
        "",
    ]
