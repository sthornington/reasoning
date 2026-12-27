"""Ask for the route as a short sequence of labels instead of its endpoint alone."""

import re

from route_wording import FMT, folder, run_cpu, trials

DIRECT_END = "Return that single letter."
LIST_END = "Return the letters reached at each step in order, separated by spaces. Omit the starting letter."
BASE = folder(FMT) / "letters"


def path_letters(prompt, steps):
    start = re.search(r"Begin on ([A-Z])\.", prompt)[1]
    edges = dict(re.findall(r"([A-Z]) -> ([A-Z])", prompt))
    chain = []
    here = start
    for _ in range(steps):
        here = edges[here]
        chain.append(here)
    return tuple(chain)


def items():
    result = []
    for i, steps, j, extra, kind, prompt, gold, stage, last in trials():
        if kind != "new":
            continue
        if not prompt.endswith(DIRECT_END) or path_letters(prompt, steps)[-1] != gold:
            raise ValueError("Different route or question")
        question = prompt.removesuffix(DIRECT_END) + LIST_END
        result.append((i, steps, j, extra, "letters", question, gold, stage, last))
    if len({t[5] for t in result}) != 288:
        raise ValueError("Missing or repeated question")
    return result


def score(t, r):
    _, steps, _, _, _, prompt, gold, *_ = t
    correct = path_letters(prompt, steps)
    answer = r["answer"]
    valid = bool(r["done"] and re.fullmatch(r"[A-Z]( [A-Z])*", answer))
    parts = tuple(answer.split()) if valid else ()
    exact = len(parts) == steps
    # Score the last emitted letter only when the requested shape is correct.
    return (
        exact and parts[-1] == gold,
        parts == correct,
        valid,
        exact,
        parts[:1] == correct[:1],
        parts[:2] == correct[:2],
        not r["done"],
        r["tokens"],
    )


def audit(t, r):
    """Secondary error partition. Never change the strict score."""
    expected = path_letters(t[5], t[1])
    if not r["done"] or not re.fullmatch(r"[A-Z](?:,? +[A-Z])*", r["answer"]):
        return "invalid"
    given = tuple(re.findall(r"[A-Z]", r["answer"]))
    if given == expected:
        return "exact" if score(t, r)[1] else "separator"
    if given == expected[: len(given)]:
        return "early"
    if given[: len(expected)] == expected:
        return "late"
    return "wrong"


def result_rows(data, direct):
    from statistics import mean

    from followups import row
    from route_wording import STEPS
    from route_wording_report import compare

    result = []
    for step in STEPS:
        for extra in (False, True):
            group = data[step, extra]
            endpoint, complete, valid, length, first, second, cut, tokens = zip(
                *group.values(), strict=True
            )
            sets = sum(all(group[i, j][1] for j in range(3)) for i in range(24))
            matched = direct[step, "new", extra]
            gain, lost, net, ci = compare(group, matched)
            result.append(
                row(
                    step,
                    7 if extra else 6,
                    sum(valid),
                    sum(length),
                    sum(first),
                    sum(second),
                    sum(complete),
                    sets,
                    sum(endpoint),
                    sum(v[0] for v in matched.values()),
                    gain,
                    lost,
                    net,
                    ci,
                    sum(cut),
                    f"{mean(tokens):.1f}",
                )
            )
    return result


def report():
    from collections import Counter, defaultdict

    from followups import row
    from route_wording import destination, read, validate
    from route_wording_report import groups

    final = BASE / "complete.json"
    if not final.is_file():
        return []
    plan = items()
    rows = validate(read(final), plan)
    original = trials()
    direct = groups(original, validate(read(destination(FMT)), original))
    data = {}
    errors = defaultdict(Counter)
    for t, r in zip(plan, rows, strict=True):
        i, step, j, extra, *_ = t
        data.setdefault((step, extra), {})[i, j] = score(t, r)
        errors[step, extra][audit(t, r)] += 1
    columns = ("exact", "separator", "early", "late", "wrong", "invalid")
    return [
        "### Does writing one letter per step help?",
        "",
        "On the same Q4 CPU file and 24 table sets, change only the last sentence of the new wording. Request a space-separated list of visited letters in order, excluding the start. The model chooses when to stop. Both conditions have a 24-token limit. This is a prompt comparison using unchanged weights.",
        "",
        "Letters counts replies consisting only of space-separated capital letters. Length also requires the requested count. First and First two count correct prefixes among valid lists. Path requires every position and the exact length. All requires three exact paths for a set. End requires the correct last letter and length. Direct counts correct answers when requesting just the final letter. Gains and losses compare End with Direct. The 95% intervals resample table sets. Tokens is the mean total generated per list request.",
        "",
        "| Steps | Tables | Letters | Length | First | First two | Path /72 | All /24 | End | Direct | Gained | Lost | Net pp | 95% interval | Cut | Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        *result_rows(data, direct),
        "",
        "After observing comma-separated lists, we checked how much of the failure could be punctuation. This secondary audit accepts commas followed by spaces and extra spaces. Early means a shorter correct prefix. Late means the full correct sequence followed by extra letters. Wrong means a mismatch before the shorter sequence ends. The strict scores above are unchanged.",
        "",
        "| Steps | Tables | Exact | Separator only | Early | Late | Wrong | Unreadable or cut |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *(
            row(step, 7 if extra else 6, *(counts[c] for c in columns))
            for (step, extra), counts in sorted(errors.items())
        ),
        "",
    ]


if __name__ == "__main__":
    run_cpu(FMT, items(), BASE)
