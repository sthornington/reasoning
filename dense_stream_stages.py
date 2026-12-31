"""Attribute completed search gains and losses to the first affected decision."""

from collections import Counter

import dense_stream_fold_trial as trial
from followups import row
from width_study import read

s = trial.s
CATALOGS = ("Search A", "Search B")
FAIL = ("first", "later", "extra", "answer", "invalid")
START = "**Which part of a search changed after the rank-eight repair?**"


def compare(old, new):
    if (
        not old
        or old.keys() != new.keys()
        or (set(old.values()) | set(new.values())) - set(FAIL) - {"right"}
    ):
        raise ValueError("Inconsistent search stages")

    def selected(data, *stages):
        return {q for q, v in data.items() if v in stages}

    before = selected(old, "right")
    after = selected(new, "right")
    first_old = selected(old, "first")
    first_new = selected(new, "first")
    shared = selected(old, "right", "answer") & selected(new, "right", "answer")
    gained = Counter(old[q] for q in after - before)
    lost = Counter(new[q] for q in before - after)
    return (
        [
            len(new),
            len(new) - len(first_new),
            len(first_old - first_new),
            len(first_new - first_old),
            len(after),
            len(after - before),
            len(before - after),
            len(shared),
            len(before & shared),
            len(after & shared),
        ],
        [[freq[f] for f in FAIL] for freq in (gained, lost)],
        [sum(v == f for v in new.values()) for f in FAIL],
    )


def panels(data):
    by_catalog = [{q: v for q, v in data.items() if q[0] == name} for name in CATALOGS]
    if (
        len(data) != 192
        or any(not d for d in by_catalog)
        or sum(map(len, by_catalog)) != len(data)
    ):
        raise ValueError("Changed search catalogs")
    return dict(zip(("Both", "A", "B"), (data, *by_catalog), strict=True))


def profile(k, arm):
    import dense_report

    task = s.TOOLS
    path = trial.marker(k, arm, task)
    result = trial.stage(k).checked(arm, task)
    return panels(dense_report.diagnostic(read(path)["data"], result["search"]))


def report():
    if not any(
        trial.marker(k, trial.fold.ZERO, s.TOOLS).is_file() for k in trial.fold.LAYOUTS
    ):
        return []
    rows, errors, changes = [], [], []
    for k in trial.fold.LAYOUTS:
        group = trial.p.EXPECTED[k]
        baseline = profile(k, trial.BEFORE)
        for arm in (trial.BEFORE, *trial.ORDER):
            if not trial.marker(k, arm, s.TOOLS).is_file():
                continue
            current = baseline if arm == trial.BEFORE else profile(k, arm)
            for panel, old in baseline.items():
                totals, flips, counts = compare(old, current[panel])
                rows.append(row(group, arm, panel, *totals))
                if panel == "Both":
                    errors.append(row(group, arm, totals[4], *counts))
                    if arm in trial.fold.EDITS[1:]:
                        changes.extend(
                            row(group, arm, kind, *v)
                            for kind, v in zip(("Gained", "Lost"), flips, strict=True)
                        )
    return [
        START
        + " [Compare each run with its own unedited cut](ACTIVATIONS.md#which-part-of-an-independent-search-changes-after-repair). Open counts correct first requests. Solved requires the exact request sequence and complete answer. Shared counts cases where both models requested the right evidence in order and then tried an answer. Old and New count correct answers within that shared subset. This subset can change between comparisons.",
        "",
        "| Group | Fit | Catalog | Cases | Open | Open gained | Open lost | Solved | Gained | Lost | Shared | Old | New |",
        "|---:|---|---|" + "---:|" * 10,
        *rows,
        "",
        "First failure across both catalogs. First and Later count wrong or missing requests. Extra counts further requests after finding all required evidence. Answer and Invalid separate unsuccessful answers from unrecognized or missing replies.",
        "",
        "| Group | Fit | Solved | First | Later | Extra | Answer | Invalid |",
        "|---:|---|" + "---:|" * 6,
        *errors,
        "",
        "For each gained search, the stage shows the former failure. For each lost search it shows the new failure.",
        "",
        "| Group | Fit | Change | First | Later | Extra | Answer | Invalid |",
        "|---:|---|---|" + "---:|" * 5,
        *changes,
        "",
    ]
