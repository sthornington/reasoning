"""Distinguish the internal role ranking from the student's generated replies."""

import rule_covary_trial as test
import rule_family_stats as stats
from followups import row
from width_study import read

fit, r = test.fit, test.r


def pairs(scores):
    return fit.probe.trace.PAIRS(scores)


def exchanges(data, teacher, groups):
    lines = []
    before = pairs(data["results"]["after"]["scores"])
    for k in test.ARMS:
        arm = data["results"][k]
        hits = pairs(arm["scores"])
        added, lost, better, worse, tied, p = stats.grouped(
            groups, before & teacher, hits & teacher
        )
        lines.append(
            row(
                k,
                arm["scores"].count("correct"),
                len(hits),
                len(hits - before),
                len(before - hits),
                len(hits & teacher),
                len(teacher - hits),
                added,
                lost,
                better,
                worse,
                tied,
                f"{p:.4f}",
            )
        )
    return [
        "### Does the token signal change full answers?",
        "",
        "On the same fifth panel, [replace the 24 clue responses](ACTIVATIONS.md#do-opposed-attention-heads-improve-the-generated-answer) at the first answer token. The original model finishes the reply. After is Project with work. Empty closes the work section immediately. Five, Middle and Late supply the two-head scores at blocks 5, 13 and 25 respectively, at a scale of ten. Mean and Last use the two simpler block 5 readouts at the same scale.",
        "",
        "Rule and Clues use block 5 scores from the other instruction or opposite clues. Reverse negates the scores. Double uses a scale of twenty. Early and Early-double also replace the gate with the same model’s gate from before work. Original responses, work and captured activations must match the earlier run. The decoder checks self replacement and exact token rollback. These comparisons use saved prompt activations and an externally timed intervention.",
        "",
        "Gains and losses compare with After. The final eight columns restrict the comparison to teacher successes. Better, Worse and Tied compare the total retained per group. The two-sided p-value exchanges the two result labels within each of twelve groups, enumerating 4,096 assignments. No correction for multiple comparisons. All results are exploratory.",
        "",
        "| Source | Answers /144 | Pairs /72 | Gained | Lost | Kept | Missed | Teacher gains | Teacher losses | Better | Worse | Tied | Grouped p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


@r.trial.mix.source_snapshot()
def report():
    if not fit.DONE.exists():
        return []
    data = fit.checked()
    cfg = read(fit.DONE)["config"]
    teacher = set(cfg["teacher"])
    groups = stats.families(r.PANELS[fit.TEST])
    rows = []
    for layer in fit.cap.LAYERS:
        scores = data[str(layer)]["rows"]
        mean = set(scores["mean"][3])
        for method in fit.METHODS:
            one, three, both, IDs = scores[method]
            hits = set(IDs)
            gain, loss, better, worse, tied, p = stats.grouped(groups, mean, hits)
            rows.append(
                row(
                    layer,
                    method,
                    one,
                    three,
                    both,
                    len(hits),
                    len(hits & teacher),
                    gain,
                    loss,
                    better,
                    worse,
                    tied,
                    f"{p:.4f}",
                )
            )
    return [
        "### What do the attention inputs reveal about each clue?",
        "",
        "The [two-head test](ACTIVATIONS.md#can-two-attention-heads-read-the-clues-together) uses only prompt tokens before the student starts work. We learned twelve value directions from training mentions and one common key from 128 pairs the teacher solved on two separate training panels. At inference the probe receives all token activations and no person labels. Heads subtracts two attention averages with opposite queries. Covariance is the first-order approximation. This idealized computation omits rotary position and native quantization. Mean and Last learn from the same role targets without the mention labels.",
        "",
        "All twelve names compete. One and Three count questions on which the highest and lowest scores identify the two respective roles. Both requires both roles on one question. Pairs requires both roles for both instructions. Other rule exchanges the two instructions within the same pair. Other clues takes the scores from the reversed clues with the same instruction. No scores in this table are generated answers.",
        "",
        f"Teacher overlap counts successes among the {len(teacher)} pairs the 120B teacher solved at 768 tokens. Changes compare all pairs with Mean at the same block. Better, Worse and Tied count groups of six. Grouped p exchanges the two labels within each group under the null, using all 4,096 assignments and a two-sided test. These exploratory comparisons have no adjustment for multiple testing.",
        "",
        "| Block | Method | One /144 | Three /144 | Both /144 | Pairs /72 | Teacher overlap | Gains | Losses | Better | Worse | Tied | Grouped p |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *(exchanges(test.checked(), teacher, groups) if test.DONE.exists() else []),
    ]
