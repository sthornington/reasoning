"""Count hard misses and unfinished answers on exactly the same teacher-won pairs."""

from statistics import mean

import matched_width as matched
import portable_reasoning as portable
from condition_report import interval
from followups import row
from reasoning_guard import ANCESTORS, MODES, ROOT, expected_id, validate
from reasoning_guard_report import TITLES, transition
from width_study import read
from work_curve import candidates

MODE = "deliberating"
BUDGETS = (192, 384, 576, MODES[MODE])


def breakdown(rows, target):
    """Separate a missed deadline, a completed error, and a mixture within each pair."""
    pairs = {}
    uids = set()
    for r in rows:
        if r["uid"] in uids or (r["correct"] and not r["done"]):
            raise ValueError("Invalid question outcome")
        uids.add(r["uid"])
        key = r["uid"].rsplit("-", 1)[0]
        pairs.setdefault(key, []).append(r)
    if not target <= pairs.keys() or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("Unmatched retention panel")
    by_deadline = {n: set() for n in BUDGETS}
    losses = {"time": set(), "wrong": set(), "both": set()}
    for key, pair in pairs.items():
        if all(r["correct"] for r in pair):
            # HF and Portable exclude the terminating EOS from a finished reply.
            need = max(r["length"] + 1 for r in pair)
            if need > BUDGETS[-1]:
                raise ValueError("Finished after deadline")
            for n in BUDGETS:
                if need <= n:
                    by_deadline[n].add(key)
        elif key in target:
            cut = any(not r["done"] for r in pair)
            wrong = any(r["done"] and not r["correct"] for r in pair)
            losses["both" if cut and wrong else "time" if cut else "wrong"].add(key)
    if target != (target & by_deadline[BUDGETS[-1]]).union(*losses.values()):
        raise ValueError("Accounting mismatch")
    return by_deadline, losses


def load():
    for name in ("student", "wide", "core"):
        if not (ROOT / name / "complete.json").is_file():
            continue
        data = read(ROOT / name / (MODE + ".json"))
        validate(data, expected_id(name), MODE)
        yield name, "Native · " + ANCESTORS[name], data
    for name, title in candidates().items():
        folder = portable.destination(name, matched.FMT, False)
        if (folder / (MODE + "-complete.json")).exists():
            data, _ = portable.checked(name, matched.FMT, MODE)
            yield name, "Q4 · " + title, data


def report():
    from drift_fit import ARMS, SOURCE
    from drift_fit import name as refit

    if not (ROOT / "teacher/complete.json").exists():
        return []
    data = read(ROOT / "teacher" / (MODE + ".json"))
    _, ref, skills = validate(data, expected_id("teacher"), MODE)
    target = {k for k, v in ref.items() if v}
    table = []
    groups = []
    comparisons = []
    panels = {}
    for name, title, ctrl in load():
        by, loss = breakdown(ctrl["rows"], target)
        hit = by[BUDGETS[-1]]
        panels[name] = (title, ctrl, hit)
        kept = len(target & hit)
        table.append(
            row(
                title,
                *(len(v) for v in by.values()),
                kept,
                *(len(v) for v in loss.values()),
                kept + len(loss["time"]),
                sum(r["correct"] for r in ctrl["games"]),
            )
        )
        for skill, keys in skills.items():
            goal = target & set(keys)
            groups.append(
                row(
                    title,
                    TITLES[skill],
                    len(goal),
                    len(goal & hit),
                    *(len(goal & v) for v in loss.values()),
                    len(set(keys) & hit - target),
                )
            )
    if not table:
        return []
    core, wide = matched.name("core"), matched.name("wide")
    links = [("wide", "core"), ("wide", wide), ("core", core), (wide, core)]
    links.extend((core, k) for k in candidates() if k not in (wide, core))
    links.extend((SOURCE, refit(k)) for k in ARMS)
    for left, right in links:
        if left not in panels or right not in panels:
            continue
        a, orig, x = panels[left]
        b, new, y = panels[right]
        delta = [100 * (int(k in y) - int(k in x)) for k in ref]
        comparisons.append(
            row(
                a,
                b,
                len(y - x),
                len(x - y),
                len((target & x) - y),
                len((target & y) - x),
                f"{mean(delta):+.2f}",
                interval(delta) if any(delta) else "No differences observed",
                *transition(orig, new),
            )
        )
    out = [
        "### How much of the reasoning gap is unfinished work?",
        "",
        f"The 120B teacher solved {len(target)} pairs out of 112 at the 768-token limit. The first four columns count all student pairs finished correctly by each deadline, counting the end token. They are cumulative observations from the same run. They do not measure speed on another device.",
        "",
        "Kept counts teacher successes that survived. For the rest, Time means every failure in the pair was a timeout. Wrong means all replies finished and at least one failed, including an empty or malformed final answer. Both means one timed out and the other finished incorrectly. Ceiling adds back every time-only loss, assuming all unfinished replies could be fixed and all completed replies stayed fixed. It is an optimistic bound for that intervention alone. Games are separate.",
        "",
        "| Student | 192 | 384 | 576 | 768 | Kept | Time | Wrong | Both | Ceiling | Games /24 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]
    if comparisons:
        out += [
            "### Which successes survive the change in width or format?",
            "",
            "Gain and Loss refer to complete pairs among all 112. Lost from teacher and Restored to teacher restrict the comparison to pairs the 120B model solved. The net change in percentage points uses 2,000 paired bootstrap resamples for an exploratory 95% interval. The last four columns count individual answers, including how many reversals involved a timeout. Both trained widths use the same training settings. Moving from native BF16 to Q4 also changes the runtime.",
            "",
            "| Before | After | Gain | Loss | Lost from teacher | Restored to teacher | Net pp | 95% interval | New right | Prior cut | Lost | New cut |",
            "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
            *comparisons,
            "",
        ]
    return out + [
        "### Which capabilities need more than a longer deadline?",
        "",
        "Each row contains 16 question pairs. The three loss columns divide the missing teacher successes as above. Extra counts pairs the student solved that the teacher missed.",
        "",
        "| Student | Capability | Teacher | Kept | Time | Wrong | Both | Extra |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *groups,
        "",
    ]
