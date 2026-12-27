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


def report():
    fixed = []
    swaps = []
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
    ]
