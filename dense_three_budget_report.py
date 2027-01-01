"""Compare thought, a matched quick teacher and held-out single-prompt decisions."""

from statistics import mean

import dense_three_budget_trial as trial
import dense_three_stock_report as stock_report
import dense_three_threshold_report as costs
from dense_action_parent import isolated
from dense_channel_report import table
from dense_three_tail_report import clustered
from followups import row

fit = trial.fit
teacher = fit.teacher
stock = teacher.stock
TITLE = "**Can four rows learn what the teacher gains from deliberation?**"
ANCHOR = "can-four-rows-learn-what-the-teacher-gains-from-deliberation"


def milestones():
    yield from (teacher.marker(k) for k in teacher.PANELS)
    yield fit.READY
    yield stock.DEST
    for p in trial.PANELS:
        yield trial.marker(p, fit.RESET)


def replies(data):
    return [text.strip() if done else "" for _, text, _, done, *_ in data]


def teaching():
    rows = []
    old = {}
    for panel in (teacher.SHORT, teacher.LONG):
        if not teacher.marker(panel).is_file():
            continue
        doc = teacher.checked(panel)
        qs = teacher.cases(panel)
        text = replies(doc["rows"])
        for k in ("parcel", "inventory"):
            ids = [i for i, q in enumerate(qs) if q.kind == k]
            right = {i for i in ids if text[i] == qs[i].answer}
            if len(ids) != 384:
                raise ValueError("Missing training comparison")
            old.setdefault(k, right)
            rows.append(
                row(
                    panel,
                    k,
                    len(ids),
                    sum(text[i] in ("YES", "NO") for i in ids),
                    len(right),
                    len(right - old[k]),
                    len(old[k] - right),
                    sum(doc["rows"][i][4] == "limit" for i in ids),
                    f"{mean(doc['rows'][i][2] for i in ids):.1f}",
                )
            )
    return [
        "Calibration only. The same 768 requests in the two teacher modes. Gains and losses compare each mode with direct answers. Limit counts forced endings of the reasoning phase. Tokens are mean generation charges. The direct teacher can spend 24 tokens. Thinking mode allows up to 768, with time reserved for a final response.",
        "",
        *table("Mode/Task/Count/Valid/Right/Gained/Lost/Limit/Tokens", rows, 2),
    ]


def fitting():
    if not fit.READY.is_file():
        return []
    d = fit.checked()
    return [
        "Signal reconstruction from stored files on 2,304 calibration inputs. Guard is the largest change on protected commands. After is the root mean square drift on continuation inputs. Short and Long are root mean square errors against the two teachers. Swap uses the deliberated answer for the other name after interchanging gates. The final two columns count signed agreement with the deliberated answer before and after swapping the gates, respectively.",
        "",
        *table(
            "File/Guard/After/Short/Long/Swap/Agree/Swap agree",
            [
                row(k, *(f"{v:.5f}" for v in m[:5]), *m[5:])
                for k, m in d["stats"].items()
            ],
            1,
        ),
    ]


def scores(qs, text):
    """Keep test units distinct even though all presentations share base cases."""
    if len(qs) != 768 or len(text) != len(qs) or any(q.limit != 1 for q in qs):
        raise ValueError("Expected the middle cutoffs")
    lookup = {q.uid: i for i, q in enumerate(qs)}
    if len(lookup) != len(qs):
        raise ValueError("Repeated examination question")
    hits = {i for i, q in enumerate(qs) if text[i] == q.answer}
    groups = {k: {i for i in hits if qs[i].kind == k} for k in stock.KINDS}
    groups.update({k: set() for k in ("switch", "stable", "removal", "six")})
    for i, q in enumerate(qs):
        if q.kind != stock.SUBTRACT:
            continue
        where = {k: lookup[q._replace(kind=k).uid] for k in stock.KINDS}
        if all(j in hits for j in where.values()):
            groups["six"].add(i)
        if where[stock.LESS] in hits and where[stock.MORE] in hits:
            groups["removal"].add(i)
        if q.query == 0:
            j = lookup[q._replace(query=1).uid]
            if i in hits and j in hits:
                groups["switch" if q.answer != qs[j].answer else "stable"].add(i)
    return groups


def compare(qs, texts):
    results = {arm: scores(qs, answers) for arm, answers in texts.items()}
    units = (*stock.KINDS, "switch", "stable", "removal", "six")
    rows = [
        row(name, *(len(groups[k]) for k in units)) for name, groups in results.items()
    ]
    details = []
    acquired = []
    if teacher.SHORT in results and teacher.LONG in results:
        for k in units:
            direct = results[teacher.SHORT][k]
            long = results[teacher.LONG][k]
            novel = long - direct
            for name, outcomes in results.items():
                if name == teacher.SHORT:
                    continue
                hits = outcomes[k] & novel
                acquired.append(
                    row(
                        name,
                        k,
                        len(direct & long),
                        len(direct - long),
                        len(novel),
                        len(hits),
                        len(novel - hits),
                    )
                )
    for ref in (teacher.SHORT, teacher.LONG):
        if ref not in results:
            continue
        for name in results:
            if name == ref or name == teacher.SHORT:
                continue
            before = teacher.SHORT if name == teacher.LONG else fit.QUIET
            if before not in results:
                continue
            for k in units:
                scope = results[ref][k]
                keep = scope & results[name][k]
                base = scope & results[before][k]
                details.append(
                    row(
                        ref,
                        name,
                        k,
                        len(scope),
                        len(keep),
                        len(scope - keep),
                        len(keep - base),
                        len(base - keep),
                    )
                )
    return [
        "Middle cutoffs on the independent stock panel. There are 128 cases per presentation from eight scenarios. Switch and Stable require both requested names after subtraction, 32 pairs each. Removal requires the correct change under a one-digit intervention. Six requires all six answers. Each of these last two tests covers 128 groups.",
        "",
        *table(
            "File/Parcel/Shelf/Zero/Subtract/Less/More/Switch/Stable/Removal/Six",
            rows,
            1,
        ),
        "Teacher successes and losses. Gains and losses for student files compare with Quiet within each teacher’s successes. The Long row compares the deliberating teacher with the direct teacher.",
        "",
        *table("Teacher/File/Unit/Solved/Kept/Missed/Gained/Lost", details, 3),
        *(
            [
                "Cases solved only with deliberation. Both, Direct only and Long only compare the two teacher modes. Recovered and Missing score each file on Long only. Long provides the upper reference for that subset.",
                "",
                *table(
                    "File/Unit/Both/Direct only/Long only/Recovered/Missing",
                    acquired,
                    2,
                ),
            ]
            if acquired
            else []
        ),
    ]


def bias(qs, texts):
    """Compare newly solved cases to constant choices and to paired responses."""
    if teacher.LONG not in texts:
        return []
    if (
        len(qs) != 768
        or {q.world for q in qs} != set(range(8))
        or any(len(v) != len(qs) for v in texts.values())
        or sum(q.answer == "YES" for q in qs) != 384
    ):
        raise ValueError("Incomplete balanced controls")
    models = {**texts, "always yes": ["YES"] * len(qs), "always no": ["NO"] * len(qs)}
    success = {
        name: {i for i, q in enumerate(qs) if q.answer == values[i]}
        for name, values in models.items()
    }
    direct = success[teacher.SHORT]
    novel = success[teacher.LONG] - direct
    yes = success["always yes"]
    rows = []
    for name, values in models.items():
        correct = success[name]
        joint = scores(qs, values)["six"]
        rows.append(
            row(
                name,
                values.count("YES"),
                values.count("NO"),
                len(correct),
                len(correct & direct),
                len(direct - correct),
                len(correct & novel & yes),
                len((correct & novel) - yes),
                len(joint),
            )
        )
    changes = []
    for a, b in (
        (teacher.SHORT, teacher.LONG),
        (fit.SHORT, fit.LONG),
        ("always yes", fit.LONG),
    ):
        if a not in success or b not in success:
            continue
        gain = success[b] - success[a]
        loss = success[a] - success[b]
        delta = [0] * 8
        for i in gain | loss:
            delta[qs[i].world] += 1 if i in gain else -1
        changes.append(row(a, b, len(gain), len(loss), *clustered(delta)))
    return [
        "The 768 middle-cutoff prompts have 384 correct answers of each polarity. Counts of YES and NO describe model outputs. Kept and Missed use the direct teacher as reference. New YES and New NO count correct decisions on cases solved by the deliberating teacher alone. The final column requires all six presentations. Constant choices are scoring controls and never see the input.",
        "",
        *table("File/YES/NO/Right/Kept/Missed/New YES/New NO/Six", rows, 1),
        "Changes on all middle-cutoff answers. Low and High are the middle 95% of net changes when resampling the eight whole scenarios.",
        "",
        *table("From/To/Gained/Lost/Net/Low/High", changes, 2),
    ]


def examination():
    if not stock.DEST.is_file():
        return []
    qs = teacher.cases(teacher.EXAM)
    indices = [i for i, q in enumerate(stock.questions()) if q.limit == 1]
    if [stock.questions()[i] for i in indices] != qs:
        raise ValueError("Changed examination order")
    direct = replies(stock.reference().checked()["rows"])
    texts = {teacher.SHORT: [direct[i] for i in indices]}
    if teacher.marker(teacher.EXAM).is_file():
        texts[teacher.LONG] = replies(teacher.checked(teacher.EXAM)["rows"])
    lines = []
    panel = trial.STOCK
    if trial.marker(panel, fit.RESET).is_file():
        s = trial.stage(panel)
        s.checked(panel, fit.RESET)
        r = isolated(costs)
        r.trial, r.gain = s, s.gain
        runtime = []
        outputs = {fit.prior.pairs.TEACHER: (direct, None)}
        for arm in fit.ORDER[:-1]:
            records, h, sec, rss = s.checked(panel, arm)
            runtime.append(r.cost(panel, arm, sec, rss, len(records)))
            answers = [text.strip() if seq[-1] == 2 else "" for seq, text in records]
            texts[arm] = [answers[i] for i in indices]
            outputs[arm] = (answers, h)
        lines = [
            "Independent 24-token generation on all 2,304 stock questions. Restoring Matched reproduced every signal and answer.",
            "",
            *stock_report.assess(stock.questions(), outputs),
            *r.cost_table(runtime),
        ]
    return (
        lines
        + compare(qs, texts)
        + stock_report.instructions(qs, texts)
        + bias(qs, texts)
    )


def report():
    if not teacher.marker(teacher.SHORT).is_file():
        return []
    lines = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *teaching(),
        *fitting(),
        *examination(),
    ]
    if trial.marker(trial.TOOLS, fit.RESET).is_file():
        r = isolated(costs)
        r.trial = trial.stage(trial.TOOLS)
        r.gain = r.trial.gain
        lines.extend(r.tools())
    return lines
