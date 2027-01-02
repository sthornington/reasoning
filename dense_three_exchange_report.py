"""Training-only physical substitution screen and independent generated decisions."""

from types import SimpleNamespace

import dense_three_exchange_offset as offset
import dense_three_exchange_repeat as repeat
import dense_three_exchange_trial as t
import dense_three_frozen_report as earlier
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

s = t.screen
TITLE = "**Which equal-size feed-forward swaps recover a comparison?**"
ANCHOR = "which-equal-size-feed-forward-swaps-recover-a-comparison"


def milestones():
    yield s.READY
    yield repeat.READY
    for p in t.m.PANELS:
        for a in offset.ORDER:
            yield offset.marker(p, a)
    yield t.m.fresh.reference.LONG
    for arm in t.ORDER:
        for a in t.WRITES:
            yield t.marker(arm, t.TASK, a)
        for p in (t.TOOL, *t.LOGIC):
            yield t.marker(arm, p)


def stage_metrics(data):
    rows = []
    for name in (
        s.LABEL,
        *(str(v[0]) for v in s.design()[1]),
        s.BEST,
        s.RANDOM,
        s.WORST,
    ):
        result = data[name][2]
        for k, a in enumerate(t.WRITES):
            if k and name not in s.ARMS:
                continue
            cells = []
            for start in (0, 64):
                gap, err, source, right, lost, gain = s.metrics(
                    data["parent"], result, start, k
                )
                cells.extend([f"{gap:.4f}", f"{err:.4f}", source, right, lost, gain])
            rows.append(row(name, a, *cells))
    return rows


def changed(entries):
    base = entries[t.BASE][0]
    return {
        k: [a[0] for a, b in zip(base, entries[k][0], strict=True) if a != b]
        for k in (t.BEST, t.MATCH, t.ADVERSE)
    }


def replicate(training):
    data = repeat.checked()
    rows = []
    for arm in repeat.ORDER:
        for k, name in enumerate((*s.HEADS, "recentered")):
            bias = repeat.offset(training, arm) if k == 3 else 0.0
            gap, mid, total, *counts = repeat.measure(
                data["parent"], data[arm][2], k % 3, bias
            )
            rows.append(
                row(
                    arm,
                    name,
                    f"{bias:.4f}",
                    f"{gap:.4f}",
                    f"{mid:.4f}",
                    f"{total:.4f}",
                    *counts,
                )
            )
    return [
        "Replication uses the 16 remaining training subjects with all four layouts fixed. Each row includes 128 comparisons requiring both directions. Midpoint measures the error of the mean of each pair of scores. The mean squared individual error equals the mean squared midpoint error plus one quarter of the mean squared gap error. Recentered adds the mean single-projection score error on the four original fitting subjects to every new score. This is an offline calculation.",
        "",
        *table(
            "Body/Module/Offset/Gap/Midpoint/Error/Source/Right/Lost/Gained", rows, 2
        ),
    ]


def offsets():
    rows = []
    notices = []
    for p, name in ((t.m.OLD, "Original"), (t.m.NEW, "Price")):
        ready = [a for a in offset.ORDER if offset.marker(p, a).exists()]
        if not ready:
            continue
        if ready != list(offset.ORDER[: len(ready)]):
            raise ValueError("Missing earlier intercept run")
        done = offset.RESET in ready
        notices.append(name + (" rollback verified." if done else " rollback pending."))
        if done:
            offset.local.study(p).verify(t.C)
        qs = t.m.PANELS[p].exam()
        for a in ready:
            raw, seconds, rss = offset.results(p, a)
            if a == offset.RESET:
                continue
            signs, exact = earlier.prior.earlier.study.score.hits(
                qs, [(text, ids[-1] == 2) for ids, text in raw]
            )
            if a == offset.BASE:
                before = exact
            rows.append(
                row(
                    name,
                    a,
                    len(signs),
                    len(exact),
                    earlier.counts(exact)[1],
                    *earlier.effect(qs, before, exact),
                    f"{seconds:.2f}",
                    f"{rss:.1f}",
                )
            )
    if not rows:
        return []
    return [
        "Only the stored intercept of the original smaller body’s single projection changed. Recenter adds the training offset. Opposite subtracts it. Each panel has 768 supplied histories and 384 negation pairs. Net intervals resample subjects within topic. Timings and peak host memory include repeat checks. Results are preliminary until rollback.",
        "",
        *table(
            "Panel/Intercept/Signs/Exact/Pairs/Kept/Gained/Lost/Net/Low/High/Seconds/RSS MiB",
            rows,
            2,
        ),
        " ".join(notices),
        "",
    ]


def transfer():
    answers, costs, refs = [], [], []
    notices = []
    reference = t.m.fresh.reference
    qs = t.m.fresh.exam()
    target = None
    if reference.LONG.exists():
        raw, _ = reference.checked(True)
        target = earlier.prior.earlier.study.score.hits(
            qs, [(txt, done) for _, txt, _, done, _ in raw]
        )[1]
    for a in t.WRITES:
        current = [arm for arm in t.ORDER if t.marker(arm, t.TASK, a).is_file()]
        if not current:
            continue
        if current != list(t.ORDER[: len(current)]):
            raise ValueError("Nonsequential exchange controls")
        complete = t.RESET in current
        notices.append(
            a.capitalize()
            + (" rollback verified." if complete else " rollback pending.")
        )
        for arm in current:
            records, _, sec, rss = t.checked(arm, t.TASK, a)
            if arm == t.RESET:
                continue
            exact = earlier.prior.earlier.study.score.hits(
                qs, [(text, ids[-1] == 2) for ids, text in records]
            )[1]
            if arm == t.BASE:
                before = exact
            answers.append(
                row(
                    a,
                    arm,
                    len(exact),
                    earlier.counts(exact)[1],
                    earlier.wording(exact)[2],
                    *earlier.effect(qs, before, exact),
                )
            )
            if target is not None:
                refs.append(row(a, arm, *earlier.overlap(before, exact, target)))
            costs.append(row(a, arm, f"{sec:.2f}", f"{rss:.1f}"))
    if not answers:
        return []
    out = [
        "Generated price answers with the same module across all bodies. All changes compare to the original 491 MB body. Negation and paraphrase each require both complete answers in 384 pairs. The net intervals resample the 24 subjects within topic. Rows are preliminary until rollback is checked.",
        "",
        *table(
            "Module/Body/Exact of 768/Negation/Paraphrase/Kept/Gained/Lost/Net/Low/High",
            answers,
            2,
        ),
        " ".join(notices),
        "",
    ]
    if refs:
        out.extend(
            [
                "Overlap with the deliberating teacher on the same supplied evidence. Missing counts all its successes absent from the tested body.",
                "",
                *table(
                    "Module/Body/Teacher/Kept before/Kept now/Lost/Gained/Missing",
                    refs,
                    2,
                ),
            ]
        )
    return out + [
        "Native generation with 32 additional repeat checks. Peak process memory excludes separate device allocations.",
        "",
        *table("Module/Body/Seconds/RSS MiB", costs, 2),
    ]


def controls():
    rows = []
    audit = isolated(earlier.prior.audit)
    audit.fit = SimpleNamespace(BASE=t.BASE)
    audit.study = SimpleNamespace(
        logic=t.m.old.sessions.logic,
        REPLAY=t.m.old.sessions.REPLAY,
        COMPARE=t.ORDER,
        verify_logic=lambda c, p: t.checked(t.RESET, p),
        test=SimpleNamespace(
            stage=lambda c, p: SimpleNamespace(
                checked=lambda key, arm: t.checked(arm, key)
            )
        ),
    )
    for p in t.LOGIC:
        if t.marker(t.RESET, p).is_file():
            rows.extend(audit.guard(t.C, p))
    result = []
    if rows:
        result.extend(
            [
                "Unaided reasoning. Changes count gains and losses on direct teacher successes relative to the unmodified small body after rollback.",
                "",
                *table(
                    "Panel/Unit/Body/Right/Teacher/Kept/Missed/Gained/Lost", rows, 3
                ),
            ]
        )
    if t.marker(t.RESET, t.TOOL).is_file():
        t.checked(t.RESET, t.TOOL)
        teacher = audit.study.logic.parent.prior.control.logic.native.study.previous.route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
            1
        ]
        first = t.checked(t.BASE, t.TOOL)[0]
        scores = []
        for arm in t.ORDER[:-1]:
            hits, _, _, seconds, _ = t.checked(arm, t.TOOL)
            for k in ("search", "reading"):
                scores.append(
                    row(
                        k,
                        arm,
                        *audit.prior.retention(first[k], hits[k], teacher[k]),
                        f"{seconds:.2f}",
                    )
                )
        result.extend(
            [
                "Independent evidence sessions and reading controls with the single projection fixed. Seconds cover all sessions combined. Rollback reproduced requests and replies.",
                "",
                *table(
                    "Task/Body/Right/Teacher/Kept/Missed/Gained/Lost/Seconds", scores, 2
                ),
            ]
        )
    return result


def report():
    if not s.READY.exists():
        return []
    data = s.checked()
    layers = changed(data)
    budget = data[t.BASE][1]
    selected = ", ".join(map(str, sorted(layers[t.BEST])))
    other = ", ".join(map(str, sorted(layers[t.ADVERSE])))
    out = [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        f"Each small body with its adapter occupies {budget['bytes']:,} bytes and contains {budget['parameters']:,} parameters before the identical decision module. Selected combines substitutions in blocks {selected}. Matched restores the same groups in these blocks and changes which surviving groups pay for them. Adverse combines the lowest ranked swaps in blocks {other}. The original body and all comparison scores reproduced after rollback.",
        "",
        "Each numbered row changes a single feed-forward group of 256 channels, restoring one group within that same block. The ranking uses only the first gap column for the labels projection. Gap measures root mean square error relative to the larger body in the score difference between opposite directions. Error compares individual scores. Smaller is better for each. The remaining counts require both directions correct for each of 32 pairs. Lost and gained compare to the larger body.",
        "",
        "Fit and check each cover four different training subjects. The check subjects were withheld from swap selection. Both subsets reuse the wordings and subjects previously used to train the decision module. This CPU diagnostic fixes the annotated threshold position. End-to-end evaluation uses the model’s chosen position.",
        "",
        *table(
            "Body/Module/Fit gap/Error/Source/Right/Lost/Gained/Check gap/Error/Source/Right/Lost/Gained",
            stage_metrics(data),
            2,
        ),
    ]
    if repeat.READY.exists():
        out.extend(replicate(data))
    if t.marker(t.BASE, t.TASK).exists():
        out.extend(transfer())
    return out + offsets() + controls()
