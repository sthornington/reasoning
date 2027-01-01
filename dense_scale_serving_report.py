"""Compare complete trajectories and exact openings under a serving factorial."""

import dense_scale_serving as t
from dense_channel_report import table
from followups import row

TITLE = "**Does serving change the apparent effect of an edit?**"
s, f = t.s, t.f


def milestones():
    yield t.VERIFY
    for mode in t.SETTINGS:
        for m in t.FILES:
            yield t.marker(mode, m)


def native():
    guide = s.checked(s.SEARCH, f.GUIDE)
    evidence = s.checked(s.SEARCH, f.SAFE)
    if [x[-1] for x in guide] != [x[0] for x in evidence]:
        raise ValueError("Guide endpoints differ")
    return {
        f.ZERO: [x[0][1] for x in guide],
        f.GUIDE: [x[-1][1] for x in guide],
        f.SAFE: [x[-1][1] for x in evidence],
    }


def differences(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def switches(left, right):
    return {
        i: (x, y)
        for i, (x, y) in enumerate(zip(left, right, strict=True))
        if x != y and x in s.SOURCES and y in s.SOURCES
    }


def matches(a, b):
    return sum(b.get(i) == pair for i, pair in a.items())


def scores(data, teacher):
    hits, seq = data
    return (
        hits["search"] & teacher["search"],
        hits["reading"] & teacher["reading"],
        [x[1] for x in seq],
        sum(x[2] > 0 for x in seq),
    )


def analysis(records, endpoints):
    actions, changes, weight, panels = [], [], [], []
    for (mode, m), (search, reading, tokens, reused) in records.items():
        base, read, old, _ = records[t.SERVED, m]
        z, r, before, _ = records[mode, f.ZERO]
        diff = differences(tokens, endpoints[m])
        panels.append((mode, m, diff))
        actions.append(
            row(
                mode,
                m,
                reused,
                differences(tokens[:72], endpoints[m][:72]),
                differences(tokens[72:], endpoints[m][72:]),
                diff,
                differences(tokens, old),
                len(search),
                len(reading),
            )
        )
        if mode != t.SERVED:
            changes.append(
                row(
                    mode,
                    m,
                    len(search - base),
                    len(base - search),
                    len(reading - read),
                    len(read - reading),
                )
            )
        if m != f.ZERO:
            initial = switches(records[t.SERVED, f.ZERO][2], old)
            active = switches(before, tokens)
            same = matches(initial, active)
            weight.append(
                row(
                    mode,
                    m,
                    len(initial),
                    len(active),
                    same,
                    len(active) - same,
                    len(search - z),
                    len(z - search),
                    len(reading - r),
                    len(r - reading),
                )
            )
    pred = {(k, m): v for k, m, v in panels}
    outcome = ""
    if all((t.ALONE, m) in pred for m in t.FILES):
        ok = all(pred[t.ALONE, m] < pred[t.SERVED, m] for m in t.FILES)
        outcome = (
            "The single uncached prediction passed on all three files."
            if ok
            else "The single uncached prediction failed on at least one file."
        )
    return actions, changes, weight, outcome


def report():
    if not t.marker(t.SERVED, f.ZERO).is_file():
        return []
    teacher = t.source.previous.mm.entry.dense_report.teacher()[1]
    if (len(teacher["search"]), len(teacher["reading"])) != (188, 48):
        raise ValueError("Different reference tasks")
    docs = {
        (mode, m): scores(t.checked(mode, m), teacher)
        for mode in t.SETTINGS
        for m in t.FILES
        if t.marker(mode, m).is_file()
    }
    actions, changes, weight, result = analysis(docs, native())
    verified = "Native token identity verification pending."
    if t.VERIFY.is_file():
        t.identity()
        verified = "The native tokenizer matched all 192 server search prefixes. Replaying the exact IDs reproduced every recorded Zero and Guide score and winner byte for byte."
    lines = [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-serving-change-the-apparent-effect-of-an-edit). Served repeats the original twelve simultaneous requests with caching. Cold disables reuse for twelve. Alone uses one uncached request at a time. Warm uses one with caching. All keep twelve slots. "
        + verified,
        "",
        "Reused counts search openings with at least one cached token. A and B count unrestricted first-token disagreements with native replay out of 72 and 120. Changed compares all 192 openings with Served for the same file. Searches and readings count completed teacher successes with autonomous follow-up calls."
        + (" " + result if result else ""),
        "",
        *table(
            "Policy/File/Reused/A/B/Disagree/Changed/Search of 188/Read of 48",
            actions,
            2,
        ),
    ]
    if changes:
        lines += [
            "Within the same file, which teacher successes changed relative to Served?",
            "",
            *table(
                "Policy/File/Search gained/Search lost/Read gained/Read lost",
                changes,
                2,
            ),
        ]
    if weight:
        lines += [
            "Compare each weight edit with Zero under the same policy. A switch requires the first tokens to be different source commands. Original counts those switches in Served. Repeated requires matching both endpoints on the same request. Gained and lost count completed teacher tasks.",
            "",
            *table(
                "Policy/File/Original/Switches/Repeated/New/Search gained/Search lost/Read gained/Read lost",
                weight,
                2,
            ),
        ]
    return lines
