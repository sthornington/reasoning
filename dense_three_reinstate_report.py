"""Measure loss and rescue separately and against equal-capacity interventions."""

import math
from collections import defaultdict

import dense_three_absorb_report as physical
import dense_three_reinstate as study
from dense_channel_report import table
from dense_switch_fit import response
from followups import row

TITLE = "**Does removing a particular block’s groups break the comparison?**"
ANCHOR = "does-removing-a-particular-blocks-groups-break-the-comparison"


def milestones():
    yield study.READY
    yield study.DONE


def score(qs, records, trace):
    decoded = physical.paired.bridge.decode(qs, records)
    signs = physical.gate.signs(qs, trace)
    valid, hits, internal = set(), set(), set()
    pairs = defaultdict(list)
    for i, (q, ans, sign) in enumerate(zip(qs, decoded, signs, strict=True)):
        if response(q, ans[1]):
            valid.add(i)
            if response(q, ans[1]) == response(q, q.answer):
                hits.add(i)
        if sign == q.answer:
            internal.add(i)
        pairs[q.group, q.code, q.direction].append(i)
    correct, signals = set(), {}
    for k, v in pairs.items():
        if (
            len(v) != 2
            or {qs[j].side for j in v} != {0, 1}
            or len({qs[j].answer for j in v}) != 2
        ):
            raise ValueError("Unpaired evidence")
        if set(v) <= hits:
            correct.add(k)
        signals[k] = sum(
            trace[j] * (1 if qs[j].answer in ("YES", "A") else -1) for j in v
        )
    if not all(map(math.isfinite, signals.values())):
        raise ValueError("Nonfinite comparison change")
    return len(valid), len(internal), len(hits), correct, signals


def recovery(wide, small, removed, restored):
    """Count only lost wide successes recovered by restoring a set of groups."""
    return (
        len(wide - removed),
        len((wide - small) & restored),
        len((wide & small) - restored),
    )


def gather(study=study, qs=None):
    z = study.stage()
    if qs is None:
        qs = [q for _, q in study.states.reasoning()]
    files = study.checked()
    seen, data, rows = {}, {}, []
    for a in study.ORDER:
        raw, trace, sec, rss = z.checked(study.PANEL, a)
        info = files[study.BASE if a == study.RESET else a]
        key = info["model"], info["adapter"]
        if seen.setdefault(key, (raw, trace)) != (raw, trace):
            raise ValueError("Identical physical files did not reproduce")
        if a == study.RESET:
            continue
        valid, sign, right, both, signal = data[a] = score(qs, raw, trace)
        if len(signal) != 96:
            raise ValueError("Wrong contrast count")
        ref = data[study.BASE][-1]
        e = math.sqrt(sum((v - ref[k]) ** 2 for k, v in signal.items()) / len(ref))
        n = len(qs) + len(z.t.b.d.source.repeats(len(qs)))
        rows.append(
            row(
                a,
                info["parameters"],
                info["bytes"] + study.export.head(study.BASE).stat().st_size,
                valid,
                sign,
                right,
                len(both),
                f"{e:.4f}",
                f"{rss:.1f}",
                f"{1000 * sec / n:.2f}",
            )
        )
    return data, rows, len(seen)


def report():
    if not study.READY.exists():
        return []
    files = study.checked()
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Keep the five projections fixed. Remove the indicated block’s groups from the 540 MB model and return them separately to the unscaled 515 MB model. Other repeats the intervention on groups from other blocks with identical cost and adapter status. These are 192 calibration questions, with no independent teacher comparison in this screen.",
        "",
    ]
    if not study.DONE.exists():
        return out + [
            f"Verified {len(files)} file selections including two references. Awaiting independent replies and rollback.",
            "",
        ]
    return out + tables(*gather())


def tables(scores, detail, n):
    wide, small = [scores[a][3] for a in (study.BASE, study.SMALL)]
    plans = study.manifest()
    rows = []
    for i in study.BLOCKS:
        remove, add, other_remove, other_add = [
            scores[m + str(i)][3] for m in study.METHODS
        ]
        loss, back, cost = recovery(wide, small, remove, add)
        baseline, ctrl, also = recovery(wide, small, other_remove, other_add)
        count = len(plans[study.REMOVE + str(i)]) - len(plans[study.BASE])
        rows.append(
            row(
                i,
                count,
                loss,
                baseline,
                loss - baseline,
                back,
                ctrl,
                back - ctrl,
                cost,
                also,
            )
        )
    return [
        f"The working model got both replies right on {len(wide)} of 96 pairs. The unscaled cut got {len(small)} and lost {len(wide - small)} of the original successes. Removal loss counts working pairs lost. Recovery counts those missing pairs restored. Cost counts working pairs the smaller model kept and then lost on return. Differences subtract the matched control. Positive effects in both differences support investigating the block.",
        "",
        *table(
            "Block/Groups/Loss/Other loss/Difference/Recovery/Other recovery/Difference/Cost/Other cost",
            rows,
            1,
        ),
        f"All {n} distinct file pairs passed their checks. Repeated models and the final rollback reproduced all replies and signals. Sign supplies the answer alphabet. Drift is the root mean squared change in the signed evidence contrast against the 540 MB reference. RSS is peak process memory in MiB. Timings per input include tracing and repeats.",
        "",
        *table(
            "File/Parameters/Total bytes/Valid/Sign/Right/Pairs/Drift/RSS/ms", detail, 1
        ),
    ]
