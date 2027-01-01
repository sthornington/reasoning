"""Validate a fixed-size repair on scenarios outside the block screen."""

import dense_three_repay as trial
from dense_channel_report import table
from dense_switch_fit import response
from followups import row

old = trial.calibration
physical = old.physical
paired = physical.paired
screen = trial.screen
TITLE = "**Which block should the 515 MB file protect?**"
ANCHOR = "which-block-should-the-515-mb-file-protect"


def milestones():
    yield screen.study.DONE
    yield trial.READY
    for p in trial.PANELS:
        yield trial.marker(p)


def outside(scores):
    return {k: {x for x in v if x[1] >= 4} for k, v in scores.items()}


def measure(p, raw):
    qs = screen.data.questions()[screen.data.section(p)]
    ids = trial.indices(p)
    selected = [qs[i] for i in ids]
    records = paired.bridge.decode(selected, raw)
    actual = dict(zip(ids, records, strict=True))
    # Align the subset to the existing full-panel index. Omitted scenarios can
    # never participate in a scored pair, and are also removed from the teacher.
    padded = [actual.get(i, (q.uid, "", 0, False, None)) for i, q in enumerate(qs)]
    hits = paired.words.measure(qs, padded)[0]
    if hits != outside(hits):
        raise ValueError("A ranking scenario entered the held scores")
    invalid = sum(not response(q, x[1]) for q, x in zip(selected, records, strict=True))
    return hits, invalid


def summarize(p, models, ref):
    result = []
    for a in trial.ORDER[:-1]:
        for k in ("answer", "flip", "stable", "both", "all"):
            target = ref[k]
            base = models[trial.PLAIN][k] & target
            hits = models[a][k] & target
            result.append(
                row(
                    p,
                    k,
                    a,
                    len(models[a][k]),
                    len(target),
                    len(hits),
                    len(target - hits),
                    len(hits - base),
                    len(base - hits),
                )
            )
    return result


def compare(panels):
    values, runtime = {}, []
    refs = paired.words.teachers()
    for p in panels:
        trial.verify(p)
        z = trial.stage(p)
        values[p] = {}
        for a in trial.ORDER[:-1]:
            raw, _, sec, rss = z.checked(p, a)
            values[p][a], invalid = measure(p, raw)
            n = len(raw) + len(z.t.b.d.source.repeats(len(raw)))
            runtime.append(
                row(
                    p,
                    a,
                    invalid,
                    *(f"{v:.2f}" for v in z.buffers(p, a)),
                    f"{rss:.1f}",
                    f"{1000 * sec / n:.2f}",
                )
            )
    if len(values) == 2:
        values[physical.JOINT] = paired.combine(values, trial.PANELS)
    out = [
        "The other four scenarios per task supply 768 questions, 384 requested changes, 384 stable pairs, 192 overlapping sets of eight and 64 groups spanning all three response codes. Each reply participates in two such sets. These scenarios stayed out of the block ranking. Earlier aggregate results on them informed the design. Paired requires the same decision or set to be correct in both phrasings. Gained and Lost count changes on teacher successes against the original 515 MB cut.",
        "",
    ]
    for budget, ref in refs.items():
        out.extend([f"Teacher budget {budget}", ""])
        rows = [
            v
            for p, models in values.items()
            for v in summarize(p, models, outside(ref[p]))
        ]
        out.extend(
            table("Panel/Unit/File/Right/Teacher/Kept/Missed/Gained/Lost", rows, 3)
        )
    return out + [
        "Invalid counts unfinished or unrecognized replies. Runtime memory is in MiB. Timings per input include repeats. Both starting and rollback files produced identical answers and traces.",
        "",
        *table("Panel/File/Invalid/KV/Device/Buffers/RSS/ms", runtime, 2),
    ]


def report():
    if not screen.study.DONE.exists():
        return []
    screen.verify()
    measurements = old.gather(screen.study, screen.questions())
    effects = trial.effects(measurements[0])
    winner = trial.choose(effects)
    _, loss, recovery = next(x for x in effects if x[0] == winner)
    statement = (
        "Both differences are positive."
        if min(loss, recovery) > 0
        else "No block passed both comparisons. Treat this selection as exploratory."
    )
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Repeat both directions and both byte-matched controls on 192 prompts with familiar phrasing. The earlier calibration questions had only three successful pairs to lose. This is a new development screen using the first four scenarios per task.",
        "",
        *old.tables(*measurements),
        f"Block {winner} ranked first by the smaller of the two differences, with a loss difference of {loss} pairs and a recovery difference of {recovery}. {statement} The individual interventions changed file size. Only a separate equal-size test can measure the cost of returning these groups.",
        "",
    ]
    if trial.READY.exists():
        doc = trial.checked()
        if doc["effects"] != effects or doc["block"] != winner:
            raise ValueError("Recomputed block ranking disagrees with deployment")
        mask = doc["files"][trial.PLAIN]
        amount = mask["bytes"] + trial.s.export.head(trial.s.BASE).stat().st_size
        out.extend(
            [
                f"Protected returns {len(doc['payment'])} groups to block {winner}. Matched returns the same number to other blocks. Both make the same additional cuts. Plain80 is the original cut. Each model and adapter has {mask['parameters']:,} parameters. Each file set occupies {amount:,} bytes with the five-row comparison.",
                "",
            ]
        )
        done = [p for p in trial.PANELS if trial.marker(p).exists()]
        if done:
            out.extend(compare(done))
    return out
