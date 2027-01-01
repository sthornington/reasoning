"""Describe a matched prompt test and check recomputed signs against live generation."""

from dense_three_group_screen import GROUP  # isort: skip

import dense_three_plane_report as delivery
import dense_three_syntax_study as study
from dense_channel_report import table
from followups import row

data, fit, trial = study.data, study.fit, study.trial
TITLE = "**Which wording changes break the route correction?**"
ANCHOR = "which-wording-changes-break-the-route-correction"


def milestones():
    yield data.READY
    for cut in study.capture.CUTS:
        yield study.marker(cut)
        for p in trial.WORDS:
            yield trial.marker(p, cut, trial.RESET)


def live(cut, panels):
    rows = []
    for p, kind, old in data.CORNERS:
        if not trial.marker(old, cut, trial.RESET).exists():
            continue
        trial.verify(old, cut)
        z = trial.stage(old, cut)
        qs = data.known.questions()[data.known.section(old)]
        idx = data.prior.pairs(qs)
        for a, method in ((fit.BASE, "start"), (fit.factors.COMMON, "edit")):
            raw, h, *_ = z.checked(old, a)
            actual, stats = delivery.diagnostic(qs, idx, raw, h)
            if stats[0] - stats[2] + stats[9] != stats[1]:
                raise ValueError("Incorrect decision loss decomposition")
            prediction = study.gate.signs(qs, h)
            scores = study.reports.paired.measure(
                qs,
                [
                    [q.uid, s, 1, True, None]
                    for q, s in zip(qs, prediction, strict=True)
                ],
            )[0]
            counts = [len(study.reports.subset(scores[u], "route")) for u in fit.UNITS]
            if counts != panels[p][method][kind][:5]:
                raise ValueError(
                    "Replayed signs disagree with the live route decisions"
                )
            rows.append(
                row(
                    old,
                    a,
                    counts[0],
                    len(study.reports.subset(actual["answer"], "route")),
                    counts[3],
                    len(study.reports.subset(actual["both"], "route")),
                    stats[0],
                    stats[1],
                    stats[2],
                    stats[9],
                )
            )
    return rows


def report():
    if not data.READY.exists():
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"Two cuts in groups of {GROUP} channels. The same eight earlier route scenarios appear under eight changes in language, with 384 decisions in each condition. Flights and roads change the evidence description and its noun in the question. Travel asks whether travel is possible, Back reverses the order of the endpoint phrases, Front asks about reachability with the source first, and Reach asks about it with the destination first.",
        "",
        "Start and Edit predict answers from the comparison sign. Gate substitutes the four coefficients from the familiar flight question in the weight change only. Value substitutes the changes in the four values instead. Both substitutes both factors and Other substitutes them from the wrong requested record. The starting signal always comes from the current prompt. These diagnostic substitutions need a second prompt. They supply the correct alphabet and cannot demonstrate unaided reasoning.",
        "",
    ]
    for cut in study.capture.CUTS:
        if not study.marker(cut).exists():
            continue
        doc = study.checked(cut)
        rows, signals = [], []
        for p, variants in doc["panels"].items():
            for k in data.KINDS:
                for a in study.MODES:
                    vals = variants[a][k]
                    rows.append(row(p, k, a, *vals[:5]))
                    if a != "start":
                        signals.append(
                            row(p, k, a, f"{vals[5]:.4f}", f"{vals[6]:.4f}", vals[7])
                        )
        out.extend(
            [
                f"**{cut}**. Reconstructed starting and edited signals on 384 familiar questions agree with the decoder to within {doc['error']:.2e}. Each row scores 384 decisions, 192 relevant and 192 irrelevant changes, 96 complete sets and 32 groups covering all answer codes.",
                "",
                *table("Evidence/Question/Mode/Signs/Flip/Stable/Sets/All", rows, 3),
                "Measured independent generation on the original and changed descriptions after rollback. Route counts use 384 decisions and 96 sets. Total counts use all 1,536 questions. Lost counts correct signs followed by incorrect or unfinished replies and Gained counts the converse.",
                "",
                *table(
                    "Panel/Edit/Route signs/Route answers/Sign sets/Route sets/Total signs/Total answers/Lost/Gained",
                    live(cut, doc["panels"]),
                    2,
                ),
                "The applied change alone. Relevant gives the average movement toward the newly correct answer. Irrelevant gives the mean absolute movement when the question concerns a different record. Selective counts how often the former exceeds the latter for the same change to the evidence, out of 192.",
                "",
                *table(
                    "Evidence/Question/Mode/Relevant/Irrelevant/Selective", signals, 3
                ),
            ]
        )
    return out
