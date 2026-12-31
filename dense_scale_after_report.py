"""Count correctly recovered timeouts and displaced successes after re-fitting."""

import dense_scale_after_trial as trial
import dense_scale_recipient_trial as old
import dense_scale_transfer_report as r
from dense_channel_report import table
from dense_joint_report import retained
from followups import row

d, q = trial.d, trial.previous.prior
c, t = d.c, d.t
TAG = trial.replay.TAG
START = "**Can a change in two input projections recover unfinished replies?**"


def outcomes(qs, before, after, kinds):
    counts = [0] * 5
    for qn, a, b in zip(qs, before, after, strict=True):
        if (
            a[0] != qn.uid
            or b[0] != qn.uid
            or any(not x[3] and x[2] != 24 for x in (a, b))
        ):
            raise ValueError("Mismatched question or budget")
        if qn.kind not in kinds:
            continue
        if not b[3]:
            counts[0] += 1
        elif not r.response(qn, b[1]):
            counts[1] += 1
        if not a[3]:
            counts[2] += 1
            if b[3]:
                counts[3] += 1
                counts[4] += int(b[1].strip().upper() == qn.answer)
    return counts


def load_panel(name):
    if name == TAG:
        v = trial.sealed()
        if not v.marker(c.RESET).is_file():
            return
        u = t.student()
        u.checked(c.RESET)
        qs = t.panel().study()[t.s.TEST]
        docs = {"fit": u.checked(c.BASE), "own": u.checked("own")}
    else:
        p = trial.experiment().panel(name)
        if not p.marker(c.RESET).is_file():
            return
        v = p.stage()
        qs = p.old.s.study()[t.s.TEST]
        docs = {}
        for arm, source in (("fit", trial.previous), ("own", old)):
            u = source.experiment().panel(name).stage()
            u.checked(c.RESET)
            docs[arm] = u.checked(arm)
    v.checked(c.RESET)
    docs.update({m: v.checked(m) for m in d.ARMS})
    if len({doc["tokens"] for doc in docs.values()}) != 1:
        raise ValueError("Prompt tokens differ across treatment files")
    return qs, docs


def answers():
    performance, costs, changes = [], [], []
    for name in (TAG, q.FIRST, q.SECOND):
        panel = load_panel(name)
        if panel is None:
            continue
        qs, docs = panel
        families = {"all": {q.kind for q in qs}}
        if name == TAG:
            families.update({k: (k,) for k in t.KINDS})
            families.update(changed=t.KINDS[1:])
        for m, doc in docs.items():
            costs.append(
                row(
                    name,
                    m,
                    sum(v[2] for v in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        for family, kinds in families.items():
            results = {m: r.score(qs, doc["rows"], kinds) for m, doc in docs.items()}
            for m, (counts, _) in results.items():
                status = outcomes(qs, docs["own"]["rows"], docs[m]["rows"], kinds)
                if counts[1] + sum(status[:2]) != counts[0]:
                    raise ValueError("Invalid reply counts")
                performance.append(row(name, family, m, *counts, *status))
            for baseline in ("fit", "own"):
                for arm in d.ARMS:
                    for unit, diff in r.movements(results, baseline, arm):
                        changes.append(row(name, family, baseline, arm, unit, *diff))
    if not performance:
        return []
    return [
        "Each panel passed an exact reload. Right and Wrong count correct and incorrect reversals. Both requires both directions of the instruction. Complete requires all twelve replies. Timeouts reached the 24-token limit. Invalid counts finished replies outside the options. Of the original unit edit’s timeouts (Prior), Finished counts new completions and Recovered counts correct completions.",
        "",
        *table(
            "Panel/Family/File/Asked/Valid/Correct/Right/Wrong/Both/Complete/Timeouts/Invalid/Prior/Finished/Recovered",
            performance,
            3,
        ),
        "Changes on the same cases from each reference. The changed group excludes the parcel task.",
        "",
        *table(
            "Panel/Family/Reference/File/Unit/Before/After/Shared/Gained/Lost",
            changes,
            5,
        ),
        "Reported inference buffers and total generation time excluding model load.",
        "",
        *table("Panel/File/Tokens/MiB/Seconds", costs, 2),
    ]


def tools():
    stage = trial.experiment().panel(q.TOOLS)
    if not stage.marker(c.RESET, q.TOOLS).is_file():
        return []
    import dense_report

    gold = dense_report.teacher()[1]
    docs = {}
    for source, arms in ((trial.previous, ("fit",)), (old, ("own",)), (trial, d.ARMS)):
        reader = source.experiment().panel(q.TOOLS).stage().t
        reader.tool_checked(c.RESET)
        for m in arms:
            docs[m] = reader.tool_checked(m)
    rows = []
    for m in d.ARMS:
        scores, record = docs[m]
        info = record["data"]
        for base in ("fit", "own"):
            for key in ("search", "reading"):
                rows.append(
                    row(
                        base,
                        m,
                        key,
                        len(gold[key]),
                        len(scores[key]),
                        *retained(docs[base][0][key], scores[key], gold[key]),
                        f"{sum(info['buffers'].values()):.2f}",
                        f"{sum(info[k]['seconds'] for k in ('first', 'second')):.2f}",
                    )
                )
    return [
        "Solved includes successes outside the teacher’s set. Shared, gained and lost refer to individual teacher successes. Runtime covers both tasks combined. All reloads reproduced the recorded trajectories.",
        "",
        *table(
            "Reference/File/Task/Teacher/Solved/Before/After/Shared/Gained/Lost/Neither/MiB/Seconds",
            rows,
            3,
        ),
    ]


def report():
    if not d.READY.is_file():
        return []
    doc = d.checked(verify=True)
    rows = []
    for m in d.ARMS:
        ref, metrics = doc["refs"][m], doc["metrics"][m]
        rows.append(
            row(
                m,
                ref["parameters"],
                ref["bytes"],
                *(f"{v:.6f}" for v in metrics[:4]),
                metrics[4],
            )
        )
    return [
        START
        + " [Test design](ACTIVATIONS.md#can-a-local-change-preserve-the-first-choice-and-let-the-model-finish). Fit is the unedited compact model. Own is the original two-channel edit, reconstructed exactly. Half halves its strength. Finish suppresses the two readings after legal answers. Other uses the same number of alternative tokens. All constraints use the training split. Error measures the difference from the intended write. History, Legal and Other measure the remaining write on the three sets of training prefixes. Each norm is relative to the original opening target norm. Same counts correct signs of the original write on 288 openings.",
        "",
        *table("File/Parameters/Bytes/Error/History/Legal/Other/Same", rows, 1),
        *answers(),
        *tools(),
    ]
