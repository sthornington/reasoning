"""Compare matched training edits with the live decision signal on unseen scenarios."""

import dense_three_margin_report as prior
import dense_three_quartet_fit as focus
import dense_three_slope_fit as slope
from dense_channel_report import table
from followups import row

TITLE = "**Can a single prompt use the contrast between two training examples?**"
ANCHOR = "can-a-single-prompt-use-the-contrast-between-two-training-examples"


def milestones():
    for study in (focus, slope):
        for c in study.fit.CUTS:
            yield study.fit.marker(c)


def results(c, fit):
    doc = fit.checked(c)
    rows = [row(t, a, *doc["quartets"][a][t]) for t in fit.TASKS for a in fit.METHODS]
    return [
        *prior.calibration(c, fit),
        *table("Task/Edit/Rose/Ordered/Zero/Centered/Gain/Loss", rows, 2),
    ]


def report():
    if not any(path.exists() for path in milestones()):
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "These edits use 120B training votes. The comparison takes a single block 13 input. We withheld two of eight scenarios per task in each fold, together with all their descriptions. We repeated Four and Mean from the previous experiment exactly. Training uses the final file on its training examples. The other predictions use the fold-specific weights. First and Second count signs under each wording, Paired requires both and All four includes both mixed descriptions. Flip and Stable count pairs, Sets count all eight decisions, Codes require all three answer orientations. Intact counts successes by the wider student on the first description. Kept requires a correct sign under all four descriptions on those successes. Gained and Lost compare against Four. The answer alphabet is supplied.",
        "",
        "For each quartet we fix the scenario, requested record, rule and answer code and vary both facts. After orienting the actual comparison by rule and answer code, Rose counts positive responses to the requested increase across all four descriptions. Ordered requires both highs above both lows in each description. Zero uses the original threshold. Centered subtracts the quartet mean in each description. Gain and Loss are changes from Zero to Centered. Only this last diagnostic uses other prompts to make the decision. Each task has 384 decisions, 192 pairs and 96 quartets. The sets of eight and the quartets of four are different groupings. No generation or tool-use credit is assigned here.",
        "",
    ]
    for study, intro in (
        (
            focus,
            "Offset penalizes the quartet mean, Ignore penalizes changes due to the other record and Both does both. Rotate applies both penalties after mixing the four cells across scenarios.",
        ),
        (
            slope,
            "Pairs adds a margin on the teacher vote difference for matched changes. Separate compares both highs with both lows. Unlinked breaks the scenario match. Scale multiplies the pointwise objective by nine with no pairing.",
        ),
    ):
        active = [c for c in study.fit.CUTS if study.fit.marker(c).exists()]
        if active:
            out.extend([intro, ""])
        for c in active:
            out.extend(results(c, study.fit))
    return out
