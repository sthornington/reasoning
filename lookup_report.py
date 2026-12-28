"""Aggregate only the verified transfers and independent deployments."""

import lookup_cost
import lookup_trial as t
import next_lookup as x
from condition_report import interval
from followups import row


def transfer():
    if not x.DONE.exists():
        return []
    data = x.checked()
    results = {k: v["scores"] for k, v in data["effects"].items()}
    notes = []
    if x.TRAINED.exists():
        import lookup_train

        for k, v in lookup_train.checked().items():
            results[k.removeprefix("lookup-")] = v["scores"]
        notes = [
            "The [refits](ACTIVATIONS.md#does-the-timing-of-the-scale-fit-matter) start at the same 2.08B file and repeat the donor's 24 updates directly on each selected group. The full fit also uses the same trainable sites as the 2.69B donor.",
            "",
        ]
    labels = {
        "base": "2.08B before",
        "quiet": "Quiet six",
        **{k.removeprefix("lookup-"): name for k, name in x.FILES.items()},
    }
    lines = []
    for split in x.PANELS:
        orig = data["base"][split]
        for k, scores in {"base": data["base"], **results}.items():
            s = scores[split]
            delta = [a - b for a, b in zip(s["pairs"], orig["pairs"], strict=True)]
            lines.append(
                row(
                    split.title(),
                    labels[k],
                    *s["correct"],
                    s["whole"],
                    s["early"],
                    s["extra"],
                    f"{s['criterion'] - orig['criterion']:+.3f}",
                    interval(delta) if k != "base" else "–",
                )
            )
    sites = []
    for k in ("top", "quiet", "random"):
        ids = data["sites"][k]
        sites.append(
            row(
                labels[k],
                *(
                    ", ".join(
                        map(
                            str,
                            sorted(
                                int(key.split(".")[1])
                                for key in ids
                                if "." + kind + "_norm." in key
                            ),
                        )
                    )
                    for kind in ("attn", "ffn")
                ),
            )
        )
    return [
        "## Can a borrowed scale restore a missing lookup?",
        "",
        "The [activation test](ACTIVATIONS.md#can-a-compressed-model-learn-when-to-make-the-second-request) supplies the first correct request and response. The donor learned with one extra card at 2.69B. We transferred its learned normalization scales onto a 2.08B model after sorting and refitting the output weights. Test only the next action's first token. Absent and Wrong month require a lookup. Present requires an answer. Whole requires all three actions for the subject. Early counts answers with no measurement. Extra counts searches with the right measurement already present.",
        "",
        "Change measures the gain in mean log probability of the required action type on Absent and Present. Wrong month is excluded from selection. The descriptive 95% intervals resample the six subject pairs. Discovery results include selection effects. Replication changes the catalog, year and wording.",
        "",
        "| Set | Scales | Absent /12 | Present /12 | Wrong month /12 | Whole /12 | Early | Extra | Change | Interval |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        *lines,
        "",
        *notes,
        "Layer numbers start at zero. Quiet is a diagnostic intervention. Each other edit was written to a separate 1,254,497,184-byte file and checked against the activation results after reload.",
        "",
        "| Selection | Attention layers | Feed-forward layers |",
        "|---|---|---|",
        *sites,
        "",
    ]


def successes(record):
    return {(role, uid) for role in x.CONDITIONS for uid in record[role]["wins"]}


def subject_switch(sc):
    """Hold the visible evidence fixed and ask about the other exhibit."""
    return {
        (name, above)
        for name, above in sc["present"]["wins"]
        if (t.book.TOPICS[t.book.TOPICS.index(name) ^ 1], above) in sc["other"]["wins"]
    }


def autonomous():
    lines = []
    stages = []
    for mode, cap in t.e.pr.MODES.items():
        names = {**t.FILES, **t.LONG_ONLY}
        data = {k: t.checked(k, mode) for k in names if t.marker(k, mode).exists()}
        for k, sc in data.items():
            wins = successes(sc)
            complete = set.intersection(*(sc[m]["wins"] for m in x.CONDITIONS))
            first, decoy, immediate, enough, grounded = [
                sum(sc[m][metric] for m in x.CONDITIONS)
                for metric in ("first", "decoy", "immediate", "sufficient", "grounded")
            ]
            other = 72 - first - decoy - immediate
            if other < 0 or not len(wins) <= grounded <= enough <= 72:
                raise ValueError("Inconsistent lookup accounting")
            stages.append(
                row(
                    cap,
                    names[k],
                    first,
                    decoy,
                    immediate,
                    other,
                    enough,
                    grounded,
                    len(wins),
                )
            )
            losses = [
                len(successes(data[ref]) - wins) if ref in data and k != ref else "–"
                for ref in (x.SOURCE, "teacher")
            ]
            lines.append(
                row(
                    cap,
                    names[k],
                    *(len(sc[m]["wins"]) for m in t.ROLES),
                    len(wins),
                    len(complete),
                    len(subject_switch(sc)),
                    sc["absent"]["early"] + sc["other"]["early"],
                    sc["present"]["extra"],
                    sum(sc[m]["cut"] for m in t.ROLES),
                    *losses,
                )
            )
    if not lines:
        return []
    return [
        "## Does the model seek the right month on its own?",
        "",
        "These new questions use another catalog and the same public measurements as replication. The correct first action is no longer supplied. Two cards refer to other subjects. A measurement is absent, matches the requested subject or belongs to another month. Reading supplies the correct card and measurement too. Both tools stay available. Require exactly the necessary requests, a correct decision and both citations.",
        "",
        "Lookups combines the first three columns of scores. All three counts the questions solved in every lookup condition. Switch requires both decisions to be right when the displayed evidence stays fixed but a change of subject makes the measurement irrelevant. Early counts answers immediately after the right card when a measurement was missing. Extra counts redundant calls when the right measurement was supplied. Cut includes unfinished answers across the 96 trials. The two loss columns count missing successes from the 72 lookup trials under the same policy. A dash indicates a pending comparison or the reference itself.",
        "",
        "| Tokens | File | Absent /24 | Present /24 | Wrong month /24 | Reading /24 | Lookups /72 | All three /24 | Switch /24 | Early | Extra | Cut | Before lost | Teacher lost |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "### Which source does the model try first?",
        "",
        "In all 72 lookup decisions the requested exhibit is missing. The first four counts partition the first actions into a request for the right card, a search for a distractor's month, an immediate answer and everything else. Enough counts trials with all required sources by the end. Grounded also requires the decision and both citations. Minimal excludes redundant or out-of-order calls.",
        "",
        "| Tokens | File | Right card | Distractor | Immediate | Other | Enough | Grounded | Minimal |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *stages,
        "",
    ]


def report():
    return [*transfer(), *autonomous(), *lookup_cost.report()]
