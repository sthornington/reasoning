"""Evaluate the same protected direction in two different transferred selectors."""

import dense_three_axis_trial as trial
import dense_three_prefix_report as prior
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Can one direction suppress reply tokens while preserving input scores?**"
fit = trial.fit


def study():
    z = isolated(prior)
    z.trial, z.fit, z.replay = trial.trials(), fit, trial.replays()
    return z


def milestones():
    yield from study().milestones()


def report():
    if not fit.READY.is_file():
        return []
    rows = []
    for arm, stats in fit.checked()["metrics"].items():
        step, err, rms, changed, right, triples, moved, lost, gap = stats
        rows.append(
            row(
                arm,
                fit.PARENTS[arm],
                f"{step:.3f}",
                f"{err:.2e}",
                f"{rms:.4f}",
                changed,
                right,
                triples,
                moved,
                lost,
                f"{gap:.3f}",
            )
        )
    z = study()
    engine = z.trial.stage()
    direct = isolated(prior.earlier)
    direct.trial, direct.fit = engine, fit
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-one-direction-suppress-reply-tokens-while-preserving-input-scores). The same direction is subtracted from Ordinary and Contrast with separate scales. Opposite adds it to Ordinary at the same scale. One row changes in the 712.7 MB file.",
        "",
        '<a id="can-one-direction-suppress-reply-tokens-while-preserving-input-scores"></a>',
        "",
        "Development only. Max is the largest absolute score change on the 648 protected positions. RMS measures change across every prompt position. Changed counts different initial choices and Three counts correct triples. Overtaken and Displaced use four supplied reply tokens, as in the earlier prefix experiment. Gap is the smallest score advantage of a prompt winner over the best reply token.",
        "",
        *table(
            "Key/Source/Scale/Max/RMS/Changed/Initial/Three/Overtaken/Displaced/Gap",
            rows,
            2,
        ),
        *z.independent(engine),
        *z.traces(),
        *direct.direct(),
    ]
