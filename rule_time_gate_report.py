"""Compare fixed temporal edits with Project on held-out input states and live tasks."""

import rule_opening_report as actions
import rule_time_exchange_report as exchange
import rule_time_gate_trial as test
import rule_time_replay as replay
from followups import row
from rule_tool_gate_report import paired

trial, fit, r = test.trial, test.fit, test.r
PAIRS = fit.report.PAIRS


def comparison(base, now, teacher=None):
    result = [len(base), len(now), len(now - base), len(base - now)]
    if teacher is None:
        return [*result, *(["–"] * 5)]
    return [
        *result,
        len(teacher),
        len(now & teacher),
        len(teacher - now),
        len((now - base) & teacher),
        len((base - now) & teacher),
    ]


def correct(flags):
    return {i for i, v in enumerate(flags) if v == "correct"}


def groups(task, record):
    if task == "tools":
        scores, doc = record
        sets = {}
        for name, (n, hits) in trial.general.categories("direct", scores).items():
            sets[name] = (n, hits)
            sets[name + " pairs"] = (n // 2, paired(hits))
        return sets, sum(doc[p]["seconds"] for p in ("first", "second")), doc
    doc = record
    arm = doc["modes"]["00"]
    scores = arm["scores"]
    if task == "Fifth":
        return (
            {
                "Fifth pairs": (72, PAIRS(scores)),
                "Fifth answers": (144, correct(scores)),
            },
            doc["seconds"] + arm["seconds"],
            doc,
        )
    sets = {}
    for label, suffix in (("Brief", ""), ("Extended", " extended")):
        for panel in r.b.TEST:
            sets[panel + suffix] = (72, PAIRS(scores[panel + suffix]))
        sets[label + " replies"] = (
            144 * len(r.b.TEST),
            {(panel, i) for panel in r.b.TEST for i in correct(scores[panel + suffix])},
        )
    for key in r.test.trial.GUARDS:
        sets[key] = (len(scores[key]), correct(scores[key]))
    return sets, arm["seconds"], doc


def targets(task):
    if task == "Fifth":
        return {"Fifth pairs": r.transfer.reference("Fifth", r.b.fifth, 768)}
    if task == "tools":
        answers = trial.general.teacher("direct")
        results = {}
        for name, (_, v) in trial.general.categories("direct", answers).items():
            results[name] = v
            results[name + " pairs"] = paired(v)
        return results
    result = {}
    for panel, bench in r.b.TEST.items():
        result[panel] = result[panel + " extended"] = r.transfer.reference(
            panel, bench, 24
        )
    return result


@trial.mix.source_snapshot()
def report():
    if not fit.DONE.exists():
        return []
    study = fit.checked()
    info = r.read(fit.DONE)["config"]
    scores = {"Fit": study["scores"]}
    if replay.DONE.exists():
        scores["Fifth"] = replay.checked(study)
    rows = []
    for panel, values in scores.items():
        for k in ("project", *fit.METHODS):
            n, norm = study["changes"].get(k, [0, 0])
            rows.append(
                row(panel, k, f"{n:,}", f"{norm:.4f}", *(f"{v:.4f}" for v in values[k]))
            )
    lines = [
        "### Can a static gate restore the earlier response?",
        "",
        f"The [static edit](ACTIVATIONS.md#can-one-static-gate-reproduce-the-earlier-rule-response) keeps all {info['parameters']:,} parameters and {info['bytes']:,} bytes. Fit uses {2 * sum(len(v[1]) for v in info['train'].values())} answer positions from teacher-solved pairs. Fifth uses all 144 questions outside the fit. Matched targets the response before work. Reverse takes the same code steps in the opposite direction. Flip targets the earlier response to the opposite rule. All changes are reversible within the original four-bit grid.",
        "",
        "Norm measures the Euclidean length of the decoded weight change. Same and Opposite are root mean squared errors relative to the two targets. Drift measures the change on the earlier positions. These estimates use the original file’s frozen states plus the decoded weight difference. Actual generation can change the entire work history.",
        "",
        "| Inputs | File | Changed codes | Norm | Same | Opposite | Drift |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    results, static = comparisons(
        fit.METHODS, study, "Does the saved gate improve independent answers?"
    )
    return [*lines, *results, *exchange.report(study, static)]


def comparisons(methods, study, title, *, immediate=None):
    lines, losses = [], []
    results, costs = [], []
    static = {}
    for task in test.TASKS:
        files = [k for k in methods if test.marker(k, task).exists()]
        if not files:
            continue
        teacher = targets(task)
        for k in ("project", *files):
            record = (
                trial.checked(k, task)
                if k == "project"
                else test.checked(k, task, study)
            )
            now, seconds, doc = groups(task, record)
            if task == "logic" and immediate is not None:
                immediate[k] = {
                    prompt: now[label][1]
                    for prompt, label in (
                        ("brief", "Fifth"),
                        ("extended", "Fifth extended"),
                    )
                }
            if task == "tools":
                if k == "project":
                    initial = doc
                else:
                    losses.extend(
                        "| " + k + " " + v for v in actions.divergence(initial, doc)
                    )
            if task == "Fifth":
                static[k] = now["Fifth pairs"][1]
            if k == "project":
                base = now
            if now.keys() != base.keys():
                raise ValueError("Missing outcome class")
            for name, (n, hits) in now.items():
                if (
                    n != base[name][0]
                    or len(hits | base[name][1] | teacher.get(name, set())) > n
                ):
                    raise ValueError("Unmatched task populations")
                results.append(
                    row(name, k, n, *comparison(base[name][1], hits, teacher.get(name)))
                )
            costs.append(
                row(
                    task,
                    k,
                    sum(v[0] == "limit" for v in doc["work"])
                    if task == "Fifth"
                    else "–",
                    f"{seconds:.2f}",
                    f"{sum(doc['buffers'].values()):,.2f}",
                )
            )
    if results:
        lines += [
            "### " + title,
            "",
            "Each file generates its own work and answers without activation replacement. Fifth pairs and Fifth answers allow 768 tokens. The remaining tests allow 24 per reply. A pair requires both answers. Gains and losses compare with Project. The last two columns restrict changes to the teacher’s successes. A dash indicates an unavailable or inapplicable comparison.",
            "",
            "| Test | File | Cases | Project | Solved | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *results,
            "",
            "Times exclude model loading and depend on output lengths. GPU buffers describe the runner allocations. At cap counts questions that used all 741 working tokens.",
            "",
            "| Task | File | At cap | Seconds | GPU buffers MiB |",
            "|---|---|---:|---:|---:|",
            *costs,
            "",
        ]
    if losses:
        lines.extend(
            [
                "First different parsed action or argument on every complete search or reading lost relative to Project. Invalid means the reply failed the tool grammar.",
                "",
                "| File | Task | Turn | Project | Edited | Lost |",
                "|---|---|---:|---|---|---:|",
                *losses,
                "",
            ]
        )
    return lines, static
