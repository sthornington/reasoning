"""Distinguish fixed gold histories, prefix reconstruction and autonomous decisions."""

from collections import defaultdict

import dense_report
import dense_scale_after_report as earlier
import dense_scale_command_trial as trial
import dense_scale_offset_report as audit
import dense_scale_transfer_report as r
from dense_channel_report import table
from dense_joint_report import retained
from followups import row

d = trial.d
tr, c, q, t = d.tr, d.c, earlier.q, r.t
START = "**Which command tokens survived the 2.28B cut?**"
TITLE = "**Can a layer-22 correction restore a complete response?**"


def frozen(data, pred, train):
    grouped = defaultdict(list)
    by = defaultdict(list)
    for (name, _, _, _, step, token, key), got in zip(data, pred, strict=True):
        if (name < 12) == train:
            grouped[key].append(token == got)
            by[step].append(token == got)
            by["all"].append(token == got)
    if set(by) != set(d.SECTIONS) or not grouped:
        raise ValueError("Missing command positions")
    return {key: (len(values), sum(values)) for key, values in by.items()}, {
        i for i, hits in grouped.items() if all(hits)
    }


def tokens():
    if not tr.marker(tr.x.BACK).is_file():
        return []
    data = tr.manifest()[0]
    scores = {m: tr.checked(m)["pred"] for m in tr.ORDER}
    if scores[tr.x.FIT] != scores[tr.x.BACK]:
        raise ValueError("Failed token reload")
    rows = []
    for part in d.SPLITS:
        large, l = frozen(data, scores[tr.x.PARENT], part == d.SPLITS[0])
        small, s = frozen(data, scores[tr.x.FIT], part == d.SPLITS[0])
        for pos in d.SECTIONS:
            rows.append(row(part, pos, *large[pos], small[pos][1]))
        rows.append(row(part, "entire command", large["opening"][0], len(l), len(s)))
        rows.append(
            row(part, "shared commands", large["opening"][0], len(l & s), len(l & s))
        )
    return [
        START
        + " [Design](ACTIVATIONS.md#does-matching-a-whole-tool-command-change-the-first-action). Every step uses the exact correct prefix. Opening counts the first token, Verb the rest of the action word, Argument all following fields and End the stop token. Entire command requires every prediction to be correct on the supplied prefixes. Shared counts the commands both files completed correctly. Independent tool use is scored separately.",
        "",
        *table("Split/Position/Asked/Uncut/Fit", rows, 2),
    ]


def comparisons():
    scores, costs, diffs = [], [], []
    for name in (trial.replay.TAG, q.FIRST, q.SECOND):
        direct = name == trial.replay.TAG
        v = trial.sealed() if direct else trial.experiment().panel(name).stage()
        if not v.marker(c.RESET).is_file():
            continue
        v.checked(c.RESET)
        qs, old = earlier.load_panel(name)
        docs = {"fit": old["fit"], **{m: v.checked(m) for m in d.ARMS}}
        if len({u["tokens"] for u in docs.values()}) != 1:
            raise ValueError("Changed token sequence")
        for m, doc in docs.items():
            costs.append(
                row(
                    name,
                    m,
                    sum(a[2] for a in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        families = {"all": {a.kind for a in qs}}
        if direct:
            families.update(changed=t.KINDS[1:], parcel=("parcel",))
        for family, kinds in families.items():
            records = {m: r.score(qs, u["rows"], kinds) for m, u in docs.items()}
            for m, (counts, _) in records.items():
                timeout = earlier.outcomes(
                    qs, docs["fit"]["rows"], docs[m]["rows"], kinds
                )[0]
                scores.append(row(name, family, m, *counts, timeout))
            for base in docs:
                if base == d.ALL:
                    continue
                for unit, counts in r.movements(records, base, d.ALL):
                    if unit in ("answer", "reversal", "both"):
                        diffs.append(row(name, family, base, unit, *counts))
    if not scores:
        return []
    return [
        "Direct answers at 24 tokens after exact reload checks. Changed excludes the parcel task. Right and Wrong require both sides of a reversal, Both requires both instructions and Complete requires all twelve replies.",
        "",
        *table(
            "Panel/Family/File/Asked/Valid/Correct/Right/Wrong/Both/Complete/Timeout",
            scores,
            3,
        ),
        "Changes from each reference to the whole-command fit.",
        "",
        *table("Panel/Family/Reference/Unit/Before/After/Shared/Gained/Lost", diffs, 4),
        "Reported inference buffers and generation times excluding loading.",
        "",
        *table("Panel/File/Tokens/MiB/Seconds", costs, 2),
    ]


def autonomous():
    b = trial.experiment().panel(q.TOOLS)
    if not audit.available(b):
        return []
    prior = audit.refs()
    docs = {m: prior[m] for m in ("padded", "fit")}
    docs.update(audit.tools_for(b, d.ARMS))
    rows = []
    gold = dense_report.teacher()[1]
    for m in d.ARMS:
        _, (scores, rec) = docs[m]
        raw = rec["data"]
        for base in sorted(docs.keys() - {m}) if m == d.ALL else ("fit",):
            for k in ("search", "reading"):
                rows.append(
                    row(
                        base,
                        m,
                        k,
                        len(gold[k]),
                        *retained(docs[base][1][0][k], scores[k], gold[k]),
                        f"{sum(raw['buffers'].values()):.2f}",
                        f"{sum(raw[label]['seconds'] for label in ('first', 'second')):.2f}",
                    )
                )
    return [
        "Independent generation without supplied command tokens. The first six columns of counts describe searches and the remaining five describe readings. Right request requires the correct source and key. All trajectories reproduced on reload.",
        "",
        *audit.action_rows(docs),
        "Retained teacher successes. Both requires the same case. Buffers and generation times include both tasks.",
        "",
        *table(
            "Reference/File/Task/Teacher/Before/After/Both/Gained/Lost/Neither/MiB/Seconds",
            rows,
            3,
        ),
    ]


def report():
    lines = tokens()
    if not d.READY.is_file():
        return lines
    result = d.checked(verify=True)
    costs, errors = [], []
    for m in d.ARMS:
        info = result["refs"][m]
        p = result["profiles"][m]
        costs.append(row(m, info["parameters"], info["bytes"], f"{p['guard']:.8f}"))
        for key in d.SPLITS:
            for pos in d.SECTIONS:
                n, err, added = p[key][pos]
                errors.append(row(m, key, pos, n, f"{err:.6f}", f"{added:.6f}"))
    return [
        *lines,
        TITLE
        + " [Test](ACTIVATIONS.md#does-matching-a-whole-tool-command-change-the-first-action). Zero makes no correction. Opening uses the first command token. Whole uses all token positions. Exchange uses a different training name at the same position within the same action. All four use the same 28 output directions derived from training alone. Guard measures energy added on 288 protected comparison endings relative to the average required correction on the training prefixes.",
        "",
        *table("File/Parameters/Bytes/Guard", costs, 1),
        "Local errors after serialization. Error is residual energy still unexplained relative to the missing activation. Added is the energy of the correction relative to the same denominator.",
        "",
        *table("File/Split/Position/Count/Error/Added", errors, 3),
        *comparisons(),
        *autonomous(),
    ]
