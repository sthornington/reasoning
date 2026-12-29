"""Check paired first-action changes and distinguish them from complete trajectories."""

from collections import Counter

import rule_opening as probe
from followups import row
from width_study import read

trial, codes, mix = probe.trial, probe.codes, probe.mix


def first_change(before, after):
    for i, (old, new) in enumerate(zip(before, after)):
        if old[:2] != new[:2]:
            return i + 1, old[0], new[0]
    raise ValueError("No changed action on a lost trajectory")


def divergence(original, active):
    g = trial.general.c.g
    cat = read(g.h.x.h.SNAPSHOT)
    changes = Counter()
    for p, bench in (("first", g.t.task), ("second", g)):
        for q, l, r in zip(
            bench.panel(), original[p]["rows"], active[p]["rows"], strict=True
        ):
            if not q["uid"] == l["uid"] == r["uid"]:
                raise ValueError("Mismatched decision")
            old, new = [
                g.e.score(q, v["actions"], cat, g.e.pr.MODES["direct"], bench.book)[
                    "minimal"
                ]
                for v in (l, r)
            ]
            if old and not new:
                changes[
                    (
                        "Search" if q["need"] != "read" else "Read",
                        *first_change(l["actions"], r["actions"]),
                    )
                ] += 1
    return [row(*key, n) for key, n in sorted(changes.items())]


def realized(doc):
    out = []
    for p in ("first", "second"):
        for rec in doc[p]["rows"]:
            verb, key, _ = rec["actions"][0]
            if verb == "answer":
                verb = key.split()[0]
            out.append(probe.TOKENS.index(verb) if verb in probe.TOKENS else -1)
    return out


def compare(before, after, left, right):
    matched, changes, hits, observed, both = 0, 0, 0, 0, 0
    for a, b, x, y in zip(before, after, left, right, strict=True):
        matched += b == y
        changes += a != b
        hits += a != b and a == x and b == y
        observed += x >= 0 and y >= 0 and x != y
        both += x >= 0 and y >= 0
    return [matched, changes, hits, observed, both]


def completed(doc):
    g = trial.general.c.g
    cat = read(g.h.x.h.SNAPSHOT)
    flags = []
    for p, bench in (("first", g.t.task), ("second", g)):
        for q, v in zip(bench.panel(), doc[p]["rows"], strict=True):
            if q["uid"] != v["uid"]:
                raise ValueError("Changed challenge order")
            flags.append(
                g.e.score(q, v["actions"], cat, g.e.pr.MODES["direct"], bench.book)[
                    "minimal"
                ]
            )
    return {i for i, v in enumerate(flags) if v}


def linked(was, now, forecasts, baseline, observed):
    a, b = forecasts
    predicted = {i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y}
    confirmed = {i for i in predicted if a[i] == baseline[i] and b[i] == observed[i]}
    return [
        len(cases & check)
        for cases in (now - was, was - now)
        for check in (cases, predicted, confirmed)
    ]


def report(checked):
    if not codes.DONE.exists():
        return []
    data = codes.checked()
    effects = divergence(checked("repacked", "tools")[1], checked(mix.BOTH, "tools")[1])
    lines = [
        "### Which decision first went wrong?",
        "",
        "For every previously correct trajectory lost on activating the 24 channels, compare the parsed action and argument to the muted repacked file. Turn one is the first call or verdict. Invalid includes replies that fail to parse.",
        "",
        "| Task | Turn | Muted | Activated | Lost |",
        "|---|---:|---|---|---:|",
        *effects,
        "",
        "### Can individual three-bit changes isolate the logic channels?",
        "",
        f"The [projection](ACTIVATIONS.md#can-we-isolate-the-logic-channels-from-the-four-tool-decisions) changes {sum(data['steps']):,} signed codes by one step each. Reflect takes the opposite steps at the same coordinates. Reversing either edit restores the original bytes. All group scales and unselected columns survived unchanged.",
        "",
        "Each entry measures the contribution per unit channel activation before the final RMS division. The first two columns report root mean squares across the 24 output columns for four opening tokens and for the web minus database contrast. Name drift measures the change from Combined across twelve initial name tokens. These quantities describe weights. Actual searches and logic pairs are scored separately.",
        "",
        "| File | Opening RMS | Web minus database RMS | Name drift RMS | Max name drift |",
        "|---|---:|---:|---:|---:|",
        *[
            row(k, *(f"{x:.6f}" for x in data["scores"][k]))
            for k in (mix.BOTH, *codes.METHODS)
        ],
        "",
    ]
    if not probe.DONE.exists():
        return lines
    d = probe.checked()
    rows = d["rows"]
    base = realized(checked(mix.BOTH, "tools")[1])
    was = completed(checked(mix.BOTH, "tools")[1])
    links = []
    results = []
    for k in probe.ORDER:
        if not trial.marker(k, "tools").exists():
            continue
        outcomes = realized(checked(k, "tools")[1])
        if k in trial.STUDIES:
            now = completed(checked(k, "tools")[1])
            pair = (rows[mix.BOTH]["choice"], rows[k]["choice"])
            links.append(row(k, *linked(was, now, pair, base, outcomes)))
        for label, part in (("A", slice(None, 96)), ("B", slice(96, None))):
            v = rows[k]
            gap = v["gap"][part]
            stats = compare(
                rows[mix.BOTH]["choice"][part],
                v["choice"][part],
                base[part],
                outcomes[part],
            )
            results.append(
                row(
                    label,
                    k,
                    len(gap),
                    sum(x > 0 for x in gap),
                    f"{sum(gap) / len(gap):.5g}",
                    *stats,
                )
            )
    return [
        *lines,
        "### Did the 24 channels predict the first action?",
        "",
        f"The [replay](ACTIVATIONS.md#can-the-final-block-predict-which-first-actions-change) restricts the prediction to the database, web and two verdict tokens. The relative error in reproducing the original channel products was {d['error']:.3%}. Web favored counts positive contributions from these channels to the web minus database gap before RMS division. Mean gap averages the signed contribution. Repacked removes those contributions.",
        "",
        "Matched counts predicted actions verified by ordinary generation. Predicted changes are relative to Combined. Both right requires a predicted change and both endpoints to match. Observed changes count only pairs of valid actions. Invalid replies always miss. Arguments and completion are tested separately. The two original deployments were already known when the four new forecasts were frozen.",
        "",
        "| Catalog | File | N | Web favored | Mean gap | Matched | Predicted changes | Both right | Observed changes | Both valid |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        *(
            [
                "The following exploratory comparison asks how many gained or lost complete searches and readings also had a predicted change of first action. Confirmed requires the old and new actions to match both predictions. The replay predicts the opening only.",
                "",
                "| Edit | Gained | Predicted change | Confirmed | Lost | Predicted change | Confirmed |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *links,
                "",
            ]
            if links
            else []
        ),
    ]
