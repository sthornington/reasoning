"""Compare final-layer readouts and actual next tokens on complete commands."""

import math
from collections import Counter

import dense_three_route_trace as trace
from dense_channel_report import table
from followups import row

p, f, commands = trace.probe, trace.f, trace.commands
TITLE = "**Which parts of a tool decision can we read after cutting layers?**"


def milestones():
    yield p.READY
    for key in f.CUTS:
        yield trace.marker(key)


def winners(path):
    result = []
    with path.open("rb") as src:
        for _ in range(trace.N):
            src.seek(4 * p.d.FEATURES, 1)
            stats = trace.EXTRA.unpack(src.read(trace.EXTRA.size))
            rms, eos, rival, *_, token, value = stats
            if (
                not all(math.isfinite(v) for v in stats)
                or rms <= 0
                or value != max(eos, rival)
                or value < max(stats[3:7])
                or not 0 <= token < 131072
                or token != int(token)
                or (token == 2 and value != eos)
                or (token != 2 and value != rival)
            ):
                raise ValueError("Impossible greedy token")
            result.append(int(token))
    return result


def score(pred, index, history):
    """Use the same output at the opening for both history and command scores."""
    if len(pred) != trace.N or len(history) != 2 * p.N or len(index) != commands.N:
        raise ValueError("Missing prediction")
    opening = [
        a == label for a, (_, label) in zip(pred[: 2 * p.N], history, strict=True)
    ]
    if any(not 0 <= x < 131072 for x in pred):
        raise ValueError("Invalid winner")
    rest = iter(pred[2 * p.N :])
    positions = Counter()
    totals = Counter()
    complete = {}
    stopped = 0
    for name, _, _, offset, part, target, ix in index:
        actual = pred[ix] if not offset else next(rest)
        if name < 12:
            continue
        if not p.N <= ix < 2 * p.N:
            raise ValueError("Unexpected subject")
        good = actual == target
        complete[ix] = complete.get(ix, True) and good
        totals[part] += 1
        positions[part] += good
        stopped += actual == 2 and target != 2
    if (
        next(rest, None) is not None
        or len(complete) != 48
        or [totals[k] for k in commands.SECTIONS] != [48, 24, 300, 48]
    ):
        raise ValueError("Different command counts")
    held = opening[p.N :]
    by_type = [
        sum(hit for i, hit in enumerate(held) if (i % 8 in (0, 1, 2, 4)) == search)
        for search in (True, False)
    ]
    return [
        *by_type,
        sum(all(held[i : i + 4]) for i in range(0, len(held), 8)),
        *(positions[k] for k in commands.SECTIONS),
        stopped,
        sum(complete.values()),
    ]


def report():
    if not p.READY.is_file():
        return []
    doc = p.checked()
    rows = [row(key, mode, *doc[key][mode]) for key in p.d.MODELS for mode in p.MODES]
    extra = []
    for key in f.CUTS:
        if trace.marker(key).is_file():
            found = winners(trace.checked(key))
            extra.append(
                row(key, *score(found, commands.manifest()[0], p.states.checked()))
            )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#which-parts-of-a-tool-decision-can-we-read-after-cutting-layers). "
        "Exploratory predictions on 384 early histories before the stopping edit. Hold out two of twelve subjects at once. Need and Direction each have 384 trials. Source, Verdict, Value and Combined each have 192. Value tests the side of the threshold and Combined uses its predicted sign with the instruction direction. Action requires the correct lookup or decision and the correct choice within that category. Four requires all four initial evidence states, out of 48 groups.",
        "",
        *table(
            "File/Fit/Need/Source/Verdict/Direction/Value/Combined/Action/Four", rows, 2
        ),
        *(
            [
                "Greedy next tokens with the double stopping correction and no probe, on 12 other subjects. Search and Decide count exact first tokens out of 192 each and Four is out of 48. On 48 full commands with correct prefixes, Opening has 48 tokens, Verb 24, Argument 300 and End 48. Early counts stop tokens in other positions. Entire requires every token correct. The full command uses supplied histories and does not test independent search.",
                "",
                *table(
                    "File/Search/Decide/Four/Opening/Verb/Argument/End/Early/Entire",
                    extra,
                    1,
                ),
            ]
            if extra
            else []
        ),
    ]
