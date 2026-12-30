"""Post-run bounds on the corrections available from any one YES threshold."""

import math
from itertools import chain

import dense_alias_report as alias
import dense_narrow_trial as narrow
from followups import row
from skills_probe import digest
from width_study import read

wide = alias.trial


def interval(values):
    if not values or not all(math.isfinite(y) for y, b in values):
        raise ValueError("Missing or nonfinite judgment")
    return max(x for x, b in values if not b), min(x for x, b in values if b)


def group_oracle(groups):
    bounds = [interval(group) for group in groups]
    possible = sum(lo < hi for lo, hi in bounds)
    # Any maximum with nonzero support is attained at a closed upper endpoint.
    best = max(sum(lo < t <= hi for lo, hi in bounds) for _, t in bounds)
    return possible, best


def reversals(values):
    if len(values) != 16:
        raise ValueError("Invalid table")
    total, miss = 0, 0
    for i in range(4):
        column = values[i::4]
        yes = [score for score, bit in column if bit]
        no = [score for score, bit in column if not bit]
        if not yes or not no:
            raise ValueError("Need both membership classes")
        total += len(yes) * len(no)
        miss += sum(u <= v for u in yes for v in no)
    return miss, total


def summary(tables, offset):
    if len(tables) != 68:
        raise ValueError("Incomplete form")
    groups = [
        list(chain.from_iterable(tables[i : i + 4])) for i in range(0, len(tables), 4)
    ]
    possible, best = group_oracle(groups)
    actual = {
        i
        for i, group in enumerate(groups)
        if all((v + offset >= 0) == bit for v, bit in group)
    }
    misses, total = map(sum, zip(*(reversals(x) for x in tables), strict=True))
    if len(actual) > best or best > possible:
        raise ValueError("Invalid threshold bound")
    return actual, possible, best, misses, total


def scores(runner, k, *, margins=None):
    predictions = runner.checked(k)
    doc = read(runner.marker(k))
    packet = doc["data"]["judge"]
    parts = wide.inputs()
    ps = [s for t in parts for s in wide.a.prompts(t)]
    unique = list(dict.fromkeys(ps))
    if digest(unique) != packet["prompts"]:
        raise ValueError("Inconsistent input order")
    margin = {
        p: s[0] - s[1] for p, (_, _, s) in zip(unique, packet["rows"], strict=True)
    }
    if margins is not None:
        margins[k] = margin
    offset = doc["config"]["yes"]
    result = []
    for t, (bits, _, _) in zip(parts, predictions, strict=True):
        values = [margin[x] for x in wide.a.prompts(t)]
        if [int(u + offset < 0) for u in values] != bits:
            raise ValueError("Mismatched native vote")
        result.append(list(zip(values, wide.fit.f.truth(t), strict=True)))
    return [summary(result[i : i + 68], offset) for i in range(0, 204, 68)]


def distinct(tables, training, margins):
    pairs = set()
    prompts = set()
    for items, bits in tables:
        if len(items) != 16 or len(bits) != 16:
            raise ValueError("Incomplete comparison")
        prompts.update(items)
        for j in range(4):
            column = list(zip(items[j::4], bits[j::4], strict=True))
            pairs.update((a, b) for a, u in column if u for b, v in column if not v)
    fresh = [(a, b) for a, b in pairs if a not in training and b not in training]
    return (
        len(prompts),
        len(prompts & training),
        len(pairs),
        len(fresh),
        *(sum(m[a] <= m[b] for a, b in fresh) for m in margins),
    )


def report():
    lines = []
    unique = []
    for name, runner in (("Wide", wide), ("Compact", narrow)):
        if not runner.marker(runner.RESET).is_file():
            continue
        margins = {}
        baseline = scores(runner, runner.BASE, margins=margins)
        fixed = scores(runner, runner.BIASES, margins=margins)
        outcome = scores(runner, wide.fit.BASE, margins=margins)
        shuffled = (
            scores(runner, narrow.SHUFFLE, margins=margins)
            if runner is narrow
            else None
        )
        if margins.pop(runner.BIASES) != margins[runner.BASE]:
            raise ValueError("Changed margins in the fitted threshold control")
        trained = set(wide.a.train()[1])
        for j, label in enumerate(alias.LABELS):
            parts = wide.inputs()[j * 68 : j * 68 + 68]
            tables = [(wide.a.prompts(t), wide.fit.f.truth(t)) for t in parts]
            values = distinct(tables, trained, margins.values())
            unique.append(row(name, label, *values, *([] if shuffled else ["—"])))
            plain, threshold, corrected = baseline[j], fixed[j], outcome[j]
            if plain[1:] != threshold[1:] or plain[4] != corrected[4]:
                raise ValueError("Invalid matched control")
            lines.append(
                row(
                    name,
                    label,
                    len(plain[0]),
                    len(threshold[0]),
                    plain[2],
                    plain[1],
                    len(corrected[0]),
                    corrected[2],
                    corrected[1],
                    plain[3],
                    corrected[3],
                    shuffled[j][3] if shuffled else "—",
                    plain[4],
                )
            )
    if not lines:
        return []
    return [
        "### Did the adapter change which statements rank as true?",
        "",
        "The [post-run check](ACTIVATIONS.md#does-the-truth-edit-reorder-claims-or-only-move-the-cutoff) scores all 64 judgments in a group before counting or choosing. Plain and fitted use the original weights. Fitted moves only the YES threshold learned on the discovery set. Edit uses the truth adapter. Each best column gives a single cutoff chosen with the test answers for that form. Each possible column allows a distinct cutoff per group. These are optimistic bounds, never deployed scores.",
        "",
        "Order errors compare true and false candidates for the same statement. A tie counts as a failure. The compact control permutes the teacher’s winning answers during fitting. Pairs counts every comparison in context, including repeated statements. A constant shift cannot change the ranking.",
        "",
        "| Size | Form | Plain /17 | Fitted /17 | Best plain | Possible plain | Edit /17 | Best edit | Possible edit | Plain errors | Edit errors | Shuffled errors | Pairs |",
        "|---|---|" + "---:|" * 11,
        *lines,
        "",
        "Each row below counts an exact judgment prompt once and each ordered true and false prompt pair once. Seen counts prompts in the 315 used for the truth edit. Fresh pairs exclude either prompt being seen. Errors here use only fresh pairs. Distinct pairs can still share prompts, vocabulary and rule patterns.",
        "",
        "| Size | Form | Prompts | Seen | Distinct pairs | Fresh pairs | Plain errors | Edit errors | Shuffled errors |",
        "|---|---|" + "---:|" * 7,
        *unique,
        "",
    ]
