"""Report behavioral effects of disabling earlier channels separately from export."""

import dense_three_early_trial as trial
import dense_three_sketch_report as prior
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = trial.fit
TITLE = "**Do the selected groups still look dispensable during execution?**"
ANCHOR = "do-the-selected-groups-still-look-dispensable-during-execution"


def milestones():
    for panel in trial.PANELS:
        yield trial.marker(panel, fit.RESET)


def logic():
    p = trial.CROSS
    if not trial.marker(p, fit.RESET).exists():
        return []
    data = trial.parent.crossed.cases
    qs = data.questions()
    stage = trial.experiment().stage(p)
    stage.checked(p, fit.RESET)
    orig, signal, *_ = stage.checked(p, fit.BASE)
    rows, paired = [], []
    teacher = data.reference().checked()["rows"]
    ref = [
        [q.uid, s.strip(), n, done, None]
        for q, (_, s, n, done) in zip(qs, teacher, strict=True)
    ]
    measure = prior.earlier.cross.measure
    target = measure(qs, ref)[0]
    total = {}
    for a in fit.ORDER[:-1]:
        raw, h, *_ = stage.checked(p, a)
        records = prior.prev.direct.score.bridge.decode(qs, raw)
        hits, false = measure(qs, records)
        total[a] = hits
        initial = total[fit.BASE]
        rows.append(row(a, *prior.earlier.agreement(raw, h, orig, signal), len(false)))
        for k in ("answer", "both", "all"):
            t = target[k]
            x, y = t & hits[k], t & initial[k]
            paired.append(
                row(
                    a,
                    k,
                    len(hits[k]),
                    len(t),
                    len(x),
                    len(t - x),
                    len(x - y),
                    len(y - x),
                    len(initial[k] - hits[k]),
                )
            )
    controls = []
    for n in fit.rank.BUDGETS:
        for arm in (fit.rank.CONTROL, fit.rank.PLAIN, fit.rank.ENERGY):
            for k in ("answer", "both", "all"):
                t = target[k]
                x, y = (total[s + str(n)][k] & t for s in (fit.rank.PAIRED, arm))
                controls.append(
                    row(n, arm, k, len(x & y), len(x - y), len(y - x), len(t - (x | y)))
                )
    return [
        "Each intervention uses the original weights and saves zero bytes. The control and the final restoration reproduced Joint exactly. Error is relative to the original comparison norm. Sign counts matching comparison signs and Same counts identical generated records. False changes count answers that switched when irrelevant evidence changed.",
        "",
        *table("Mask/Error/Sign/Same/False changes", rows, 1),
        "Gains and losses compare with the original on teacher successes. The final column also includes losses on problems the teacher missed.",
        "",
        *table(
            "Mask/Unit/Right/Teacher/Kept/Missed/Gained/Lost/All original losses",
            paired,
            2,
        ),
        "On the same teacher successes, compare paired selection with each alternative at equal removal budgets. Both requires all eight matched decisions. All requires those eight decisions in all three codes.",
        "",
        *table(
            "Groups/Alternative/Unit/Both students/Paired only/Alternative only/Neither",
            controls,
            3,
        ),
    ]


def report():
    if not trial.marker(trial.CROSS, fit.RESET).exists():
        return []
    z = isolated(prior)
    z.fit, z.trial = fit, trial
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *logic(),
        *z.tools(),
    ]
