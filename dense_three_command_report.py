"""Identify the earliest loss of the first search command without crediting forced choices."""

import dense_three_command_probe as study
from dense_channel_report import table
from followups import row

fit = study.fit
TITLE = "**Why did the 515 MB model make no valid tool calls?**"
ANCHOR = "why-did-the-515-mb-model-make-no-valid-tool-calls"
GROUPS = ("search", "catalog", "web", "both", "read", "logic")


def milestones():
    for c in fit.cap.CUTS:
        yield study.marker(c, fit.RESET)


def metrics(rows, groups, part):
    if part not in GROUPS:
        raise ValueError("Unknown opening type")
    selected = [
        r
        for r, g in zip(rows, groups, strict=True)
        if g == part or (part == "search" and g in ("catalog", "web", "both"))
    ]
    if not selected:
        raise ValueError("Empty command test")
    controls = (study.FACT, study.WEB)
    # Facts and Web columns use the winning coordinate, even below threshold.
    return [
        len(selected),
        sum(r[1] for r in selected),
        sum(r[0] >= 0 for r in selected),
        sum(r[5] == 0 for r in selected),
        sum(r[5] == 1 for r in selected),
        *(sum(r[j] in controls for r in selected) for j in (2, 3, 4, 6)),
        sum(r[7] == study.FACT and r[8] == study.WEB for r in selected),
    ]


def results(c):
    study.checked(c, fit.RESET)
    out = []
    for a in study.ORDER[:-1]:
        rows = study.checked(c, a)
        groups = study.examples(c, a)[2]
        for part in GROUPS:
            out.append(row(c, a, part, *metrics(rows, groups, part)))
    return out


def report():
    cuts = [c for c in fit.cap.CUTS if study.marker(c, fit.RESET).exists()]
    if not cuts:
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Replay of the first generated token. Search includes the next three rows. Read provides evidence. Logic samples 192 single-record problems. Detector counts calls crossing the detector threshold. Confident counts any of 23 coordinates crossing the slot threshold. Facts and Web count those respective winners before either threshold. The next four columns count a source token under ordinary vocabulary scores, actual generation, the detector held open, and both thresholds removed. Either counts prompts on which setting the detector and selecting each source separately produced both tokens in turn. These are diagnostic interventions. They receive no task credit.",
        "",
        *table(
            "File/Format/Group/N/Detector/Confident/Facts/Web/Vocabulary/Actual/Open/Top/Either",
            [x for c in cuts for x in results(c)],
            3,
        ),
        "All first tokens matched the independent sessions. The two runs produced identical detector and slot values. Each local intervention restored the natural token. Reopening the original weights reproduced every score and intervention.",
        "",
    ]
