"""Attribute teacher losses to the turn where they occur and compare by identity."""

import dense_reasoning_choice_checks as checks
import dense_reasoning_game_budget as trial
from dense_channel_report import table
from followups import row

g, k, transfer = trial.g, trial.k, trial.transfer
ANCHOR = "where-does-the-teacher-need-more-time"


def milestones():
    yield from map(trial.marker, trial.PANELS)


def totals(panel, mode):
    unit = trial.game(panel)
    mixed = mode == "mixed"
    if mixed:
        done = trial.checked(panel)
    elif unit.marker(g.TEACHER).exists():
        unit.checked(g.TEACHER)
    elif mode != g.DIRECT or not all(
        unit.trial(g.TEACHER, *pair).marker(g.DIRECT).exists() for pair in unit.parts()
    ):
        return None
    kept = {}
    scans = timed = failed = exit_hits = exit_timeouts = visits = tokens = 0
    for layout in g.LAYOUTS:
        won = set(range(g.q.N))
        for form in g.b.FORMS:
            pair = (layout, form)
            cases = unit.cases(*pair)
            if mixed:
                outcomes, opening, final = done[pair]
            else:
                outcomes, opening, final, _ = unit.trial(g.TEACHER, *pair).checked(mode)
            scans += len(opening)
            visits += len(final)
            timed += sum(not stop for _, _, stop in opening)
            failed += len(opening) - len(final) // 2
            exit_timeouts += sum(not stop for _, _, stop in final)
            tokens += sum(n for _, n, _ in opening + final)
            for v in cases:
                valid, right = outcomes[v.skill, v.pair, v.version]
                if not right:
                    won.discard(v.pair)
                exit_hits += int(valid and right)
        kept[layout] = won
    kept["all"] = set.intersection(*kept.values())
    if (
        scans != 288
        or visits != 2 * (scans - failed)
        or timed > failed
        or exit_hits > visits
    ):
        raise ValueError("Invalid two-turn accounting")
    return kept, [
        scans,
        failed - timed,
        timed,
        visits,
        exit_hits,
        exit_timeouts,
        tokens,
    ]


def report():
    rows, comparison = [], []
    for panel in trial.PANELS:
        unit = trial.game(panel)
        for mode in (g.DIRECT, g.LONG, "mixed"):
            if mode == "mixed" and not trial.marker(panel).exists():
                continue
            record = totals(panel, mode)
            if record is None:
                continue
            wins, stats = record
            rows.append(row(panel, mode, *stats, *(len(v) for v in wins.values())))
            if mode != "mixed":
                continue
            fresh = panel == trial.SECOND
            for arm in transfer.ARMS:
                student = unit
                if panel in (trial.FIRST, trial.SECOND):
                    if arm in transfer.switch.ARMS:
                        student = transfer.switch.gameplay(fresh)
                    elif arm in transfer.edit.ARMS:
                        student = transfer.edit.gameplay(fresh)
                    elif arm == k.f.FIXED:
                        student = k.gameplay(fresh)
                if not student.marker(arm).exists():
                    continue
                student.checked(arm)
                choices, _ = checks.outcomes(arm, g.DIRECT, student)
                for layout, goal in wins.items():
                    actual = choices[layout]
                    comparison.append(
                        row(
                            panel,
                            arm,
                            layout,
                            len(goal),
                            len(goal & actual),
                            len(goal - actual),
                            len(actual - goal),
                        )
                    )
    if not rows:
        return []
    return [
        f"**Where does the teacher need more time?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Direct uses 24 tokens per move. Deliberating allows 768. Mixed uses the direct opening and the longer exit policy on every earned turn. Reuse longer replies only on byte-identical prompts, including wrong and unfinished replies. Generate every newly earned follow-up. Each row requires all twelve combinations of layout and wording. Token counts include reused turns at their original lengths.",
        "",
        "A failed scan costs two exit opportunities. Bad scan counts completed moves rejected by the game. Unfinished scans and exits are separate. Right exits are conditional on reaching that turn. Each layout requires a correct scan and both exits in three wordings. All requires that result in all four layouts.",
        "",
        *table(
            "Panel/Teacher/Scans/Bad scan/Unfinished scan/Exits/Right exits/Unfinished exit/Tokens/Plain/Relabel/Reverse/Both/All",
            rows,
            2,
        ),
        *(
            table(
                "Panel/Student/Layout/Mixed teacher/Kept/Lost/Student only",
                comparison,
                3,
            )
            if comparison
            else []
        ),
    ]
