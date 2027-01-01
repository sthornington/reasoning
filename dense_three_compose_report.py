"""Check whether physically separate edits preserve and combine individual successes."""

from types import SimpleNamespace

import dense_three_after_report as after
import dense_three_compose_trial as trial
import dense_three_factorial_report as fresh
import dense_three_topic_report as histories
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = trial.fit
TITLE = (
    "**Can a learned record selector and better lookups work together in one file?**"
)
ANCHOR = "can-a-learned-record-selector-and-better-lookups-work-together-in-one-file"


def milestones():
    yield fit.READY
    for panel in trial.PANELS:
        yield trial.marker(panel, fit.RESET)
    yield trial.fresh.DEST


def joint(original, requests, selector, new):
    both = requests | selector
    return [
        len(new),
        len(new - original),
        len(original - new),
        len(new & both),
        len(both - new),
        len(new - (both | original)),
    ]


def searches():
    if not trial.marker(trial.TOOLS, fit.RESET).exists():
        return []
    trial.sessions().checked(fit.RESET)
    trial.request.sessions().checked(fit.RESET)
    trial.existing(fit.IDENTIFIER).checked(fit.RESET)
    goal = after.earlier.reference()
    results = {}
    records = {}
    for arm in fit.ORDER[:-1]:
        s = trial.existing(arm)
        result = s.checked(arm)
        if arm == fit.BASE:
            prior = trial.request.sessions().checked(arm)
            if result[:2] != prior[:2] or result[4] != prior[4]:
                raise ValueError("Baseline session changed")
        results[arm] = result[0]
        records[arm] = after.terminal(s, arm, goal)
    rows, changes = [], []
    for tag in ("search", "reading"):
        matched = {k: x[tag] & goal[tag] for k, x in results.items()}
        ref = [matched[k] for k in (fit.BASE, fit.REQUEST, fit.IDENTIFIER)]
        for arm in fit.ORDER[:-1]:
            rows.append(row(arm, tag, *joint(*ref, matched[arm])))
    for name, items in records.items():
        changes.append(row(name, *after.difference(records[fit.REQUEST], items)))
    return [
        "Independent cases solved by the 120B teacher, 188 searches and 48 readings. Gains and losses compare with Matched. Kept and Missed use the union of successes of Combined and Single. Additional counts successes missing from Matched and both component files. The same benchmark informed the choice of components.",
        "",
        *table("File/Task/Correct/Gained/Lost/Kept/Missed/Additional", rows, 2),
        "When the lookups succeed, compare to Combined, the lookup edit alone. Changed, Win and Loss compare replies on identical evidence. Added, Dropped, New win and Lost access track changes in retrieval.",
        "",
        *table(
            "File/Reached/Same/Added/Dropped/Changed/Solved/Win/Loss/New win/Lost access",
            changes,
            1,
        ),
    ]


def new_subjects():
    if not trial.marker(trial.FRESH, fit.RESET).exists():
        return []
    s = trial.independent()
    p = trial.FRESH
    s.checked(fit.RESET, panel=p)
    qs = trial.fresh.questions()
    by_arm = {}
    if trial.fresh.DEST.exists():
        by_arm[fresh.TEACHER] = fresh.success(
            [(a, done) for _, a, _, done in trial.fresh.reference().checked()["rows"]],
            qs,
        )
    for arm in fit.ORDER[:-1]:
        records = s.checked(arm, panel=p)[0]
        if arm == fit.BASE and records != trial.fresh.stage().checked(arm, panel=p)[0]:
            raise ValueError("Sealed reference changed")
        by_arm[arm] = fresh.success([(a, ids[-1] == 2) for ids, a in records], qs)
    z = isolated(fresh)
    z.fit = SimpleNamespace(DATE=fit.REQUEST)
    return [
        "Four matched presentations on the sealed 960 prompts. Changes in teacher successes compare with the lookup edit alone.",
        "",
        *[s.replace("to Date under", "to Combined under") for s in z.tally(by_arm, qs)],
    ]


def report():
    if not fit.READY.exists():
        return []
    fit.checked()
    follow = isolated(histories.previous)
    follow.trial, follow.fit = trial.stage(), fit
    lines = []
    if trial.marker(trial.DIRECT, fit.RESET).exists():
        lines.extend(histories.histories(fit.ORDER[:-1], trial.stage(), fit.REQUEST))
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "The files passed an exact check that applying the two edits in either order gives the same bytes. Matched is unchanged. Combined is the date and name edit. Single is the protected card selector alone. Composed joins those two changes. Plain and Opposite use the unprotected selector and the reversed protection respectively with the same lookup edit. Each compact file has 712,737,884 bytes.",
        "",
        *searches(),
        *new_subjects(),
        *lines,
        *(
            line.replace("Throughout", "Matched")
            for line in (*follow.replies(), *follow.sealed())
        ),
    ]
