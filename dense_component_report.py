"""Pair the signal decomposition with teacher wins and activation-only controls."""

import dense_component as m
import dense_interior_report as r
from followups import row

d, t = m.d, m.t


def report():
    if not m.READY.exists():
        return []
    parts = m.ready()["parts"]
    lines = [
        "### Where did the student prediction diverge from the teacher?",
        "",
        "In this [exploratory decomposition](ACTIVATIONS.md#did-a-common-offset-hide-a-useful-prediction), the first four percentages divide the predicted update's squared length into the mean shared by a quartet, each clue acting separately, and their interaction. Cosine and scale compare only the predicted interaction with the supplied one. Scale is the length ratio. Fit supplied the training examples. All other panels are development measurements.",
        "",
        "| Set | Shared | First clue | Second clue | Interaction | Cosine | Scale |",
        "|---|" + "---:|" * 6,
        *[
            row(
                split, *[f"{x * 100:.2f}%" for x in z[:4]], *[f"{x:.4f}" for x in z[4:]]
            )
            for split, z in parts.items()
        ],
        "",
    ]
    if not m.DONE.exists():
        return lines
    base = d.measured()
    data = m.checked()
    cases = t.panels()
    cfg = t.config(cases)
    lines.extend(
        [
            "All changes below act on the last prompt token. Supplied uses the teacher interaction, Score uses its best linear prediction from the teacher score alone with length matched on Fit, and Residual subtracts the unscaled prediction. Predicted is the student's own estimate. Centered subtracts the mean across related prompts. Joint keeps only the interaction in the student estimate. Triple multiplies that interaction by three. Reverse and Scrambled use the same tripled length.",
            "",
            "Each diagnostic using related prompts or teacher measurements is unavailable to a standalone student. Gains and losses compare with the captured baseline. Kept and missed use the teacher's first ordinary run. Flips count inconsistent answers to irrelevant changes. The zero-patch and rollback checks were required for this run.",
            "",
        ]
    )
    j = 0
    comparisons = []
    for split, items in cases.items():
        n = len(items)
        section = slice(j, j + n)
        raw = {}
        for doc, keys in ((base, ("baseline", *d.ARMS)), (data, (None, *m.ARMS))):
            for i, key in enumerate(keys):
                if key is not None and key not in ("negative", "permuted"):
                    raw[key] = [u[i][2] - u[i][3] for u in doc["rows"][section]]
        j += n
        reference = t.checked(cfg, cases, split)["runs"][0][t.s.REPLAY]
        lines.extend(
            [
                f"| {split.capitalize()} | Domain | Score change | Right | Gained | Lost | Groups | Kept | Missed | Flips |",
                "|---|---|" + "---:|" * 8,
            ]
        )
        for key, v in raw.items():
            for dom in ("all", *t.c.DOMAINS):
                if dom != "all" and (
                    split in (t.NULL, t.FIT)
                    or key not in ("baseline", "supplied", "score", "triple")
                ):
                    continue
                ix = [i for i, q in enumerate(items) if dom in ("all", q.domain)]
                _, teacher, _, _ = r.stats(items, reference, ix)
                old, prior, _, _ = r.stats(items, raw["baseline"], ix)
                score, hits, groups, flips = r.stats(items, v, ix)
                lines.append(
                    row(
                        key,
                        dom,
                        f"{score - old:+.4f}",
                        len(hits),
                        len(hits - prior),
                        len(prior - hits),
                        len(groups),
                        len(teacher & hits),
                        len(teacher - hits),
                        flips if split == t.NULL else "—",
                    )
                )
        lines.append("")
        if split in (t.A, t.B):
            for a, b in (
                ("supplied", "baseline"),
                ("supplied", "score"),
                ("centered", "predicted"),
                ("triple", "baseline"),
                ("triple", "scrambled"),
            ):
                comparisons.append(
                    r.interval_row(split, a + " minus " + b, items, raw[a], raw[b])
                )
    return [*lines, *r.uncertainty(comparisons)]
