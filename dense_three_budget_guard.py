"""Regression check on matched arithmetic, ordering and route problems."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_budget_trial as budget
import dense_three_donor_trial as base
import dense_three_logic_trial as logic
from binding_portable import checksum
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

SCRIPT = Path(__file__)
fit = budget.fit
ROOT = fit.ROOT / "guards"
PANEL = "reasoning"
direct = logic.profile.direct
TITLE = "**Does learning from deliberation preserve other reasoning?**"
ANCHOR = "does-learning-from-deliberation-preserve-other-reasoning"


@cache
def stage():
    z = isolated(base)
    z.ROOT, z.ORDER, z.PANELS, z.fit = ROOT, fit.ORDER, (PANEL,), fit
    z.FRESH = PANEL
    z.fresh = SimpleNamespace(READY=logic.panel.SEAL, checked=logic.inputs)
    spec = z.spec
    z.spec = lambda arm: {
        **spec(arm),
        "guard": checksum(SCRIPT),
        "test": checksum(logic.SCRIPT),
    }
    s = z.stage()
    s.CROSS, s.cases = PANEL, z.fresh
    check = s.checked

    @cache
    def verified(p, arm, file=None):
        if p != PANEL:
            raise ValueError("Unknown guard")
        result = check(p, arm, file)
        if arm in (fit.BASE, fit.RESET) and result[:2] != logic.checked(logic.BASE)[:2]:
            raise ValueError(
                "Baseline no longer reproduces earlier signals and decisions"
            )
        return result

    s.checked = verified
    return s


def marker(arm):
    return stage().marker(PANEL, arm)


def jobs():
    from campaign import Work

    deps = [
        fit.READY,
        budget.marker(budget.STOCK, fit.RESET),
        logic.marker(logic.RESET),
        direct.run.DEST,
        base.control.runner.BUILD,
    ]
    for arm in fit.ORDER:
        yield Work(
            "thought-guard-" + arm,
            marker(arm),
            (*fit.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(marker(arm))


def milestones():
    yield marker(fit.RESET)


def compare(qs, teacher, outputs):
    scorer = direct.score.bridge.scoring
    rows = []
    for kind in logic.panel.FAMILIES:
        _, goal = scorer.score(qs, teacher, [kind])
        scores = {
            name: scorer.score(qs, values, [kind])[1]
            for name, values in outputs.items()
        }
        for arm, stats in scores.items():
            for key in scorer.UNITS:
                target = goal[key]
                before = target & scores[fit.QUIET][key]
                keep = target & stats[key]
                rows.append(
                    row(
                        kind,
                        arm,
                        key,
                        len(target),
                        len(keep),
                        len(target - keep),
                        len(keep - before),
                        len(before - keep),
                        len(stats[key] - target),
                    )
                )
    return table("Task/File/Unit/Teacher/Kept/Missed/Gained/Lost/Student only", rows, 3)


def report():
    if not marker(fit.RESET).is_file():
        return []
    s = stage()
    s.checked(PANEL, fit.RESET)
    qs = logic.panel.stage().questions()
    answers = {
        a: direct.score.bridge.decode(qs, s.checked(PANEL, a)[0])
        for a in fit.ORDER[:-1]
    }
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Regression check on 1,152 previous questions about 32 problems. All models receive 24 tokens. Reversal needs both evidence states correct. Both requires this under opposite instructions. Complete requires all three answer conventions as well. Gains and losses compare with Quiet on the teacher’s successes. Student only counts correct cases the teacher missed. The original and restored files reproduced earlier replies and layer 13 measurements.",
        "",
        *compare(qs, direct.teacher_rows(qs), answers),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(PANEL, *sys.argv[1:])
