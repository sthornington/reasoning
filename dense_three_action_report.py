"""First-turn causal replay and ordinary generation from transferred action rows."""

from collections import Counter

import dense_three_action_fields as fields
import dense_three_action_trial as trial
import dense_three_topic_report as prior
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row
from width_study import read

TITLE = "**Does the student turn on the command writer but choose the wrong tool?**"
ANCHOR = "does-the-student-turn-on-the-command-writer-but-choose-the-wrong-tool"
fit = trial.fit
teacher, cross = fit.teacher, fit.cross
TYPES = ("Catalog", "Measurement", "Reading")
steps = prior.previous.route.br.steps


def milestones():
    yield cross.READY
    yield fields.READY
    yield teacher.READY
    yield fit.READY
    for panel in trial.PANELS:
        yield trial.marker(panel, fit.RESET)


def reference():
    return prior.previous.route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]


def assess(service, bench, q, item, catalog):
    tokens, text = item
    done = tokens[-1] == 2
    src = service.g.e
    kind, key = src.parse(text.strip() if done else "", done, bench.book)
    required = src.NEEDS[q["need"]]
    if required:
        want = required[0]
        right = tokens[0] == service.source.SOURCE[want]
        valid = kind == want
        correct = valid and key == src.keys(q)[want]
    else:
        right = tokens[0] in teacher.IDS[2:]
        valid = kind == "answer"
        correct = False
        if valid:
            verdict, card, value = key.split()
            correct = (
                verdict == src.target(q, catalog)
                and card == q["card"]
                and float(value) == catalog[q["month"]]["magnitude"]
            )
    return right, valid, correct


def first_turn():
    points, outputs, _, _ = cross.checked()
    service = cross.prior.stage().s
    keys = reference()["search"]
    catalog = read(service.g.h.x.h.SNAPSHOT)
    panels = dict(service.PANELS)
    groups = [[] for _ in TYPES]
    for i, (label, q, _, _) in enumerate(cross.cases()):
        name = {"first": "Search A", "second": "Search B"}[label]
        if (
            q["need"] == "read"
            or (name, (q["name"], q["condition"], q["above"])) in keys
        ):
            groups[cross.target(q)].append((i, panels[label], q))
    if sum(map(len, groups)) != 236 or len(groups[-1]) != 48:
        raise ValueError("Changed teacher controls")
    summary = []
    results = []
    for tag, group in zip(TYPES, groups, strict=True):
        enabled = sum(points[i][-2] >= cross.ACTIVE for i, _, _ in group)
        slots = Counter(points[i][0] for i, _, _ in group)
        summary.append(
            row(
                tag,
                len(group),
                enabled,
                *(slots[k] for k in range(3)),
                len(group) - sum(slots[k] for k in range(3)),
            )
        )
        for arm in cross.ORDER[:-1]:
            values = {
                i: assess(service, bench, q, outputs[arm][i], catalog)
                for i, bench, q in group
            }
            correct = {i for i, (_, _, ok) in values.items() if ok}
            if arm == cross.BASE:
                initial = correct
            results.append(
                row(
                    arm,
                    tag,
                    *(sum(v[k] for v in values.values()) for k in range(3)),
                    len(correct - initial),
                    len(initial - correct),
                )
            )
    return [
        "Replay of all 240 initial prompts. Normal and Restore exactly reproduced the original first replies. The breakdown uses the 188 searches and 48 readings solved by the 120B teacher. Enabled counts detector scores reaching 0.7. The remaining columns show the chosen action coordinate before any intervention.",
        "",
        *table("Required/Total/Enabled/Catalog/Measurement/Answer/Other", summary, 1),
        "Only the first step was changed. Enable turns the detector on. Action supplies the required source or asks for a verdict, keeping the original detector. Both does both. Swap enables the wrong source. The model chooses every argument, verdict and later token itself. Right counts the expected opening action, including either verdict on reading. Parsed requires a response of the expected type. Correct requires the exact first request or a fully correct reading. Gained and Lost compare complete first replies to Normal. These privileged tests do not score completed searches.",
        "",
        *table("Setting/Required/Right/Parsed/Correct/Gained/Lost", results, 2),
    ]


def arguments():
    if not fields.READY.is_file():
        return []
    keys = reference()["search"]
    outputs = fields.checked()
    service = cross.prior.stage().s
    panels = dict(service.PANELS)
    catalog = read(service.g.h.x.h.SNAPSHOT)
    groups = {k: [] for k in ("One", "Two", "Three", "Month")}
    for k, (i, a, _, n, _) in enumerate(fields.spans()):
        label, q, _, _ = cross.cases()[i]
        title = {"first": "Search A", "second": "Search B"}[label]
        if (title, (q["name"], q["condition"], q["above"])) in keys:
            groups["Month" if a else ("One", "Two", "Three")[n - 1]].append(
                (k, panels[label], q)
            )
    if sum(map(len, groups.values())) != len(keys):
        raise ValueError("Mismatched teacher-solved arguments")
    rows = []
    for tag, group in groups.items():
        for arm in fields.ORDER[:-1]:
            outcomes = {
                i: assess(service, bench, q, outputs[arm][i], catalog)
                for i, bench, q in group
            }
            correct = {i for i, (_, _, won) in outcomes.items() if won}
            parsed = sum(v[1] for v in outcomes.values())
            if arm == fields.BASE:
                base = correct
            rows.append(
                row(
                    arm,
                    tag,
                    len(group),
                    len(correct),
                    len(correct - base),
                    len(base - correct),
                    parsed - len(correct),
                    len(group) - parsed,
                )
            )
    return [
        "Separate argument replay on the same teacher-solved searches. All settings supply the correct source. One, Two and Three refer to the number of tokens in the catalog name. Month uses a seven-token date. Address fixes the copy position. Sequence supplies the output coordinates including the stopping step. Both supplies both. Offset shifts the supplied address by one with Sequence on. Hold uses the student's initial address throughout the reply. Other includes responses of the wrong type. Restoring Source reproduced all first-turn replies under that intervention.",
        "",
        *table("Setting/Argument/Total/Correct/Gained/Lost/Wrong key/Other", rows, 2),
    ]


def action(token):
    return {
        teacher.IDS[0]: 0,
        teacher.IDS[1]: 1,
        teacher.IDS[2]: 2,
        teacher.IDS[3]: 2,
    }.get(token, -1)


def exchanges():
    if not teacher.READY.is_file():
        return []
    doc = teacher.checked()
    gold = [
        fit.parent.e.slot(q["gold"].split()[0], 0, "opening")
        for q in list(teacher.data.examples(teacher.data.checked()["names"]))[
            : teacher.data.N
        ]
    ]
    picks = {arm: [action(r[0]) for r in values] for arm, values in doc.items()}
    rows = []
    stable = [
        a == b and a >= 0
        for a, b in zip(picks[teacher.BASE], picks[teacher.RESET], strict=True)
    ]
    for left, right in teacher.PAIRS:
        pairs = [
            (start + i, start + j)
            for start in range(0, len(gold), 10)
            for i, j in ((left, right), (right, left))
        ]
        eligible = [
            (i, j)
            for i, j in pairs
            if stable[i]
            and stable[j]
            and picks[teacher.BASE][i] == gold[i]
            and picks[teacher.BASE][j] == gold[j]
        ]
        tag = TYPES[gold[left]] + " and " + TYPES[gold[right]]
        for arm in teacher.ARMS:
            count = sum(picks[arm][i] == gold[j] for i, j in eligible)
            rows.append(
                row(
                    f"{left}–{right}",
                    tag,
                    arm,
                    len(eligible),
                    count,
                    sum(picks[arm][i] == gold[i] for i, _ in pairs),
                )
            )
    return [
        f"Development only. A 120B teacher chose an action on 960 histories. Its unrestricted first token indicated the same recognized action on {sum(stable)} histories across normal and unmodified replay. YES and NO both count as answering. Each pair has 192 directed exchanges. Eligible requires both original actions correct and stable. Donor counts the partner’s correct action within that subset. Original counts the receiver’s correct action on all 192. The final pair requires an answer in both histories.",
        "",
        *table("States/Actions/Condition/Eligible/Donor/Original", rows, 3),
    ]


def training():
    if not fit.READY.exists():
        return []
    data = fit.checked()
    lines = []
    for label in fit.ORDER[:-1]:
        norm, worst, total, correct, triples = data["results"][label]
        lines.append(
            row(label, f"{norm:.4f}", f"{worst:.2e}", f"{total:.2e}", correct, triples)
        )
    return [
        "Stored three-row edit on the original 712,737,884-byte deployment. Soft fits teacher outputs. Paired fits differences between teacher outputs. Early and Causal use changes after exchanging the final prompt state at blocks 43 and 65. Shuffle permutes block 65 coordinates. Labels uses the known next action. Guard is the maximum absolute score drift over 3,480 protected positions. Sum measures drift in the summed weights per feature. Action and Three count 960 training decisions and 96 complete catalog, measurement and answer triples.",
        "",
        *table("File/Change norm/Guard/Sum/Action/Three", lines, 1),
    ]


def independent():
    if not trial.marker(trial.TOOLS, fit.RESET).is_file():
        return []
    s = trial.sessions()
    s.checked(fit.RESET)
    goal = reference()
    rows = []
    for arm in fit.ORDER[:-1]:
        hits, seq, doc, _, _ = s.checked(arm)
        stages = steps.stages(seq, doc, goal["search"], hits["search"] & goal["search"])
        hist = Counter(stages.values())
        rows.append(row(arm, *(hist[k] for k in steps.STAGES)))
    return [
        "Independent sessions. First failure among the 188 search successes of the 120B teacher. Source and Argument refer to the first request. Extra, Invalid and Answer come after the necessary lookups. Answer counts well-formed wrong replies.",
        "",
        *table("File/Source/Argument/Second/Extra/Invalid/Answer/Solved", rows, 1),
    ]


def deployment():
    if not fit.READY.is_file():
        return []
    z = isolated(prior)
    z.trial, z.fit = trial.stage(), fit
    lines = []
    for panel in (trial.DIRECT, trial.WIND):
        if not trial.marker(panel, fit.RESET).is_file():
            continue
        z.trial.checked(fit.RESET, panel=panel)
        lines.extend(
            [
                "Supplied histories. Opening includes the verdict. Three and Ten require all three correct openings or all ten complete replies, respectively, across the 48 groups in each domain.",
                "",
                *z.histories(
                    fit.ORDER[:-1], z.trial, fit.BASE, wind=panel == trial.WIND
                ),
            ]
        )
    return [*lines, *independent(), *z.followups()]


def report():
    if not cross.READY.exists():
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *first_turn(),
        *arguments(),
        *exchanges(),
        *training(),
        *deployment(),
    ]
