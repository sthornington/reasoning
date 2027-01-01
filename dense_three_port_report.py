"""Transfer a teacher correction between cuts and compare matched controls."""

from dense_three_group_screen import GROUP  # isort: skip

from types import SimpleNamespace

import dense_three_port_trial as experiment
import dense_three_tangent_report as base
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

trial, fit = experiment.trial, experiment.fit
TITLE = "**Can a learned correction move between compressed students?**"
ANCHOR = "can-a-learned-correction-move-between-compressed-students"


def milestones():
    for cut in fit.CUTS:
        yield fit.marker(cut)
        for p in trial.PANELS:
            yield trial.marker(p, cut, trial.RESET)


def transferred():
    z = isolated(base)
    z.trial = trial
    z.fit = SimpleNamespace(**vars(fit), UNITS=base.fit.UNITS, data=base.fit.data)
    return z


def training(cut):
    doc = fit.checked(cut)
    weights = fit.prior.source.fit.checked()["files"][cut]
    size = weights["bytes"] + fit.head(cut, fit.BASE).stat().st_size
    rows = []
    for a in fit.EDITS:
        e, n, v, m, w = doc["stats"][a]
        _, d, s = doc["files"][a]
        rows.append(
            row(a, f"{e:.4f}", n, f"{v:.4f}", m, f"{w:.3f}", f"{d:.2e}", f"{s:.2e}")
        )
    return [
        f"**{fit.DONORS[cut]} to {cut}**. The target has {weights['parameters']:,} parameters in the model and adapter. The complete file set uses {size:,} bytes for every edit.",
        "",
        *table(
            "Edit/Held error/Held signs/Fit error/Fit signs/Norm/Drift/Rounding",
            rows,
            1,
        ),
    ]


def report():
    done = [c for c in fit.CUTS if fit.marker(c).exists()]
    if not done:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"The two spared cuts remove groups of {GROUP} channels using the final prompt position. History uses the whole prompt for selection and did not participate in the original shared correction fit. Transfer uses the saved donor direction and matched input activations. No new teacher answers or target labels enter the transfer.",
        "",
        "Copy removes the recipient command directions from the original change. Refit estimates the same effect on the signed comparison from zero. Value adjusts the copy to match the donor value change before gating. Anchored adjusts it to match the donor change after gating. Shuffled breaks the pairing within task, instruction and alphabet and matches the Anchored weight norm.",
        "",
        "Hold out complete scenarios in four folds of 1,152 calibration prompts. Error is the norm of the discrepancy divided by the donor effect norm. Signs count agreement on the direction of change. Fit uses the entire calibration sample. Drift measures maximum change on 96 protected command histories and Rounding the largest stored weight discrepancy. Only separate generation can measure reasoning.",
        "",
    ]
    refs = None
    for cut in done:
        out.extend(training(cut))
        if trial.marker(trial.WORDS[0], cut, trial.RESET).exists():
            if refs is None:
                refs = base.paired.prior.teachers()
            out.extend(transferred().generation(cut, refs))
        for p in (trial.REPLAY, trial.TOOLS):
            if trial.marker(p, cut, trial.RESET).exists():
                trial.verify(p, cut)
                z = isolated(base.paired.transfer)
                z.trial = trial.engine(cut)
                z.fit = z.trial.fit
                out.extend(z.tools() if p == trial.TOOLS else z.logic(p))
    return out
