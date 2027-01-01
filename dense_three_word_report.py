"""Measured gate and up responses, causal wording interventions and independent edits."""

import math
import struct
from functools import cache

import dense_three_threshold_report as reference
import dense_three_word_replay as replay
import dense_three_word_trial as trial
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

patch = replay.patch
audit = replay.audit
fit = trial.fit
bridge = reference.offset.p.direct.score.bridge
families = patch.control.logic.panel.FAMILIES
TITLE = "**Why did the teacher transfer lose replies when the wording changed?**"
ANCHOR = "why-did-the-teacher-transfer-lose-replies-when-the-wording-changed"


def milestones():
    yield fit.READY
    yield replay.READY
    yield patch.stage(patch.RESTORE).marker(patch.PANEL, patch.RESTORE)
    for p in trial.PANELS:
        yield trial.marker(p, fit.RESET)
    yield trial.fresh.REF


@cache
def scores(panel):
    source = trial.fresh.panel() if panel == trial.NEW else trial.previous.fresh
    qs = source.questions()
    rows = source.reference().checked()["rows"]
    replies = [
        [q.uid, s.strip() if done else "", n, done, patch.control.logic.panel.t.DIRECT]
        for q, (_, s, n, done) in zip(qs, rows, strict=True)
    ]
    stats, hits = bridge.scoring.score(qs, replies, families)
    return qs, stats, hits


def grade(qs, replies):
    return bridge.scoring.score(qs, bridge.decode(qs, replies), families)


def key(q):
    return q.group, q.code, q.direction, q.side


def signs(q, up, gate, active, recorded):
    slope = sum(
        (1 if i < 2 else -1) * v / (1 + math.exp(-v)) for i, v in enumerate(gate)
    )
    observed = active[0] + active[1] - active[2] - active[3]
    if not math.isclose(observed, recorded, abs_tol=2e-5, rel_tol=2e-5):
        raise ValueError("First step differs on replay")
    high = (2 * q.direction - 1) * (-1 if q.code == "ba" else 1)
    side = 2 * q.side - 1
    return (
        high * slope > 0,
        side * sum(up) > 0,
        high * side * recorded > 0,
        sum(up) * slope * recorded < 0,
    )


def audit_rows():
    if not replay.READY.exists():
        return []
    qs, _, target = scores(trial.FRESH)
    base = patch.engine.checked(patch.PANEL, fit.BASE)
    donor = patch.original()
    payload = [s.recorder().checked().read_bytes() for s in (audit, replay)]
    stride = audit.capture.STRIDE
    width = 4 * fit.w.W
    positions = []
    for i, q in enumerate(qs):
        before, after = [raw[i * stride : (i + 1) * stride] for raw in payload]
        if (
            before[:width] != after[:width]
            or before[width + 16 : width + 32] != after[width + 16 : width + 32]
        ):
            raise ValueError("Updated a gate or its input")
        detail = []
        for record, signal in zip(
            (before, after), (base[1][i], donor[1][i]), strict=True
        ):
            seq = struct.unpack_from("<12f", record, width)
            detail.append(signs(q, seq[:4], seq[4:8], seq[8:], signal))
        positions.append(detail)
    old = grade(qs, base[0])[1]["answer"]
    now = grade(qs, donor[0])[1]["answer"]
    lost = (old - now) & target["answer"]
    rows = []
    for view in patch.control.logic.panel.VIEWS:
        for kind in ("all", *families):
            ids = [
                i
                for i, q in enumerate(qs)
                if q.group.split("-")[1] == view and kind in ("all", q.kind)
            ]
            dropped = [i for i in ids if key(qs[i]) in lost]

            def count(arm, column, ids=ids):
                return sum(positions[i][arm][column] for i in ids)

            rows.append(
                row(
                    view,
                    kind,
                    len(ids),
                    count(0, 0),
                    count(0, 1),
                    count(1, 1),
                    count(1, 2),
                    count(1, 3),
                    len(dropped),
                    sum(positions[i][0][2] and not positions[i][1][2] for i in dropped),
                )
            )
    return [
        "On the earlier draw the four gates and their inputs were identical in both files. Gate counts correct rule and code signs. Before and After count correct signs of the mean up value. Signal counts correct signs of the measured delivery signal after the edit. Exceptions count sign differences with the product of the two factors. Lost counts previously correct teacher successes. Flipped counts how many losses also changed the signal from the correct sign to the wrong sign or zero.",
        "",
        *table(
            "View/Task/Total/Gate/Before/After/Signal/Exceptions/Lost/Flipped", rows, 2
        ),
    ]


def interventions():
    if not patch.stage(patch.RESTORE).marker(patch.PANEL, patch.RESTORE).exists():
        return []
    qs, _, target = scores(trial.FRESH)
    prior = grade(qs, patch.engine.checked(patch.PANEL, fit.BASE)[0])[1]
    native = grade(qs, patch.original()[0])[1]
    rows = []
    for arm in patch.ORDER:
        replies = patch.stage(arm).checked(patch.PANEL, arm)[0]
        if arm == patch.RESTORE:
            continue
        _, hits = grade(qs, replies)
        for view in patch.VIEWS:
            for metric in ("answer", "both"):
                scope = {k for k in target[metric] if k[0].split("-")[1] == view}
                old = scope & native[metric]
                now = scope & hits[metric]
                losses = scope & prior[metric] - old
                rows.append(
                    row(
                        arm,
                        view,
                        metric,
                        len(scope),
                        len(now),
                        len(now - old),
                        len(old - now),
                        len(losses),
                        len(losses & now),
                    )
                )
    return [
        "Privileged first-token exchanges with Donor. Compare to Native within teacher successes. Both requires all four answers. Prior loss counts answers or sets lost in the earlier weight edit and Restored counts how many return. No structural control reply changed. Removing the exchanges reproduced every original reply and signal.",
        "",
        *table("Patch/View/Unit/Teacher/Kept/Gained/Lost/Prior loss/Restored", rows, 3),
    ]


def reader(panel):
    z = isolated(reference)
    z.trial = trial.stage(panel)
    z.gain = z.trial.gain
    return z


def performance(panel):
    if not trial.marker(panel, fit.RESET).exists() or (
        panel == trial.NEW and not trial.fresh.REF.exists()
    ):
        return []
    z = reader(panel)
    z.trial.checked(panel, fit.RESET)
    qs, stats, target = scores(panel)
    costs, totals, retention = [], [], []
    hits = {}

    def add(arm, stats):
        totals.append(row(arm, stats[1], stats[2], stats[3], stats[5]))

    add("120B", stats)
    for arm in fit.ORDER[:-1]:
        raw, _, seconds, rss = z.trial.checked(panel, arm)
        costs.append(z.cost(panel, arm, seconds, rss, len(qs)))
        measured, hits[arm] = grade(qs, raw)
        add(arm, measured)
    for arm in fit.ORDER[:-1]:
        for unit in ("answer", "reversal", "both"):
            groups = {"all": target[unit]}
            if unit != "reversal":
                for i, names in ((1, patch.control.logic.panel.VIEWS), (2, families)):
                    for label in names:
                        groups[label] = {
                            k for k in target[unit] if k[0].split("-")[i] == label
                        }
            for label, scope in groups.items():
                retention.append(
                    z.relative(
                        arm,
                        unit + " " + label,
                        hits[arm][unit],
                        hits[fit.DONOR][unit],
                        scope,
                    )
                )
    title = (
        "Independent questions with new wording and values."
        if panel == trial.NEW
        else "Earlier questions used to diagnose wording losses."
    )
    return [
        title
        + " Original replies and signals reproduced on rollback. Both requires all four replies. Gains and losses are relative to Donor within the teacher’s successes. A zero in the Teacher column leaves retention undefined.",
        "",
        *table("File/Valid/Correct/Reversal/Both", totals, 1),
        *table("File/Unit and subset/Teacher/Kept/Missed/Gained/Lost", retention, 2),
        *z.cost_table(costs),
    ]


def report():
    if not fit.READY.exists():
        return []
    doc = fit.checked()
    rows = [row(k, *doc["cv"][k]) for k in ("old", "factor", "single")]
    drift = ", ".join(f"{v:.6f}" for v in doc["drift"])
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#"
        + ANCHOR
        + "). Training uses 32 separate problems. Gate sign accuracy below is calculated by holding out two problems per family at a time. The target is the rule and answer mapping, independent of the right answer. Old uses the inherited gates, Factor learns the instruction and code separately and Single learns their product directly.",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *table("Gate/All of 1152/Reworded of 384", rows, 1),
        f"After reloading, RMS changes on 1,128 protected training inputs were {drift} for Factor gates, Single gates and Unit premise rows respectively. Unit equalizes the strength of nonzero teacher responses. Joint combines Unit and Factor. Single combines Unit with the single product fit.",
        "",
        *audit_rows(),
        *interventions(),
        *performance(trial.NEW),
        *performance(trial.FRESH),
        *reader(trial.TOOLS).tools(),
    ]
