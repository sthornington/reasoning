"""Separate the local effect of evidence protection from its behavioral effect."""

from collections import Counter
from types import SimpleNamespace

import dense_scale_shelter_tools as t
import dense_scale_verdict_report as prior
import dense_scale_verdict_tools_report as tools
from dense_channel_report import table
from followups import row

trial, fit, w = t.trial, t.fit, t.w
earlier, mm = prior.earlier, tools.mm
TITLE = "**Can the arithmetic edit leave evidence histories alone?**"
FREE = "**Does evidence protection keep independent answers?**"
ACTION = "**Does evidence protection recover searches?**"


def milestones():
    yield fit.READY
    yield trial.marker(fit.RELOAD)
    yield trial.writer.marker(w.WRITE, fit.RELOAD)
    for name in t.PANELS[:-1]:
        yield t.stage(name).marker(t.c.RESET)
    yield t.experiment().panel(t.TOOLS).marker(t.c.RESET, t.TOOLS)


def fit_rows(doc):
    ref = doc["refs"][fit.SAFE]
    rows = []
    for m in fit.FILES:
        values = [doc["response"][k][m] for k in (fit.QUESTION, fit.SAFE, "held")]
        values += [doc[k][m][1] for k in ("train", "test")]
        rows.append(row(m, *(f"{100 * x:.5f}%" for x in values)))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-we-preserve-teacher-guidance-and-spare-whole-searches). "
        + f"The exported edit {'passed' if fit.gate(doc) else 'failed'} the internal check. Each file uses {ref['parameters']:,} parameters and {ref['bytes']:,} bytes. The fit protected a subspace with {doc['rank']:,} independent directions, including the training positions immediately before the student proposed an answer.",
        "",
        "Question and Evidence reduce the squared change that Guide makes across whole question prompts or evidence histories. Mirror applies the opposite adjustment to Guide. The first three columns compare the squared size of the edit with Guide. The last two compare the squared difference from Guide with Guide's squared effect just before an arithmetic proposal. A small difference there is desirable. None of these measures scores the answer.",
        "",
        *table(
            "File/Questions/Evidence/Held evidence/Proposal difference/New proposal difference",
            rows,
            1,
        ),
    ]


def fixed():
    if not trial.marker(fit.RELOAD).is_file():
        return []
    docs = {
        fit.ZERO: trial.checked(fit.RELOAD),
        fit.GUIDE: trial.parent.checked(fit.GUIDE),
        **{m: trial.checked(m) for m in fit.EDITS},
    }
    points = fit.v.sample(fit.p.TEST)
    rows = []
    for name in w.PANELS:
        qs, part, target, _ = earlier.sample(name)
        if len(target["answer"]) != len(qs):
            raise ValueError("Teacher misses require matching")
        truth = {i: q.answer in ("YES", "A") for i, q in enumerate(qs, part.start)}
        eligible = sum(i in truth for i, *_ in points)
        hits = {
            m: {
                i
                for (i, *_), x in zip(points, doc["margins"], strict=True)
                if i in truth and x != 0 and (x > 0) == truth[i]
            }
            for m, doc in docs.items()
        }
        guide = hits[fit.GUIDE]
        for m, hit in hits.items():
            rows.append(
                row(name, m, eligible, len(hit), len(hit - guide), len(guide - hit))
            )
    return [
        "Preference between the two answer symbols on identical work. Changes are relative to Guide. Reopening Zero restored the original scores and recorded activations.",
        "",
        *table("Panel/File/Eligible/Correct/Gained/Lost", rows, 2),
    ]


def preserved(hits):
    return all(
        a >= b
        for a, b in zip(
            earlier.counts(hits[fit.SAFE])[:4],
            earlier.counts(hits[fit.GUIDE])[:4],
            strict=True,
        )
    )


def independent():
    if not trial.writer.marker(w.WRITE, fit.RELOAD).is_file():
        return []
    docs = {
        fit.ZERO: trial.free_check(w.WRITE, fit.RELOAD),
        fit.GUIDE: trial.parent.free_check(w.WRITE, fit.GUIDE),
        **{m: trial.free_check(w.WRITE, m) for m in fit.EDITS},
    }
    rows, diffs = [], []
    passed = True
    for name in w.PANELS:
        qs, part, target, groups = earlier.sample(name)
        teacher = earlier.split(target)
        rows.append(row(name, "120B", *earlier.counts(teacher), "–", "–"))
        hits = {}
        for m, doc in docs.items():
            answers = doc["rows"][part]
            hits[m] = earlier.hits(qs, answers, target)
            rows.append(row(name, m, *earlier.counts(hits[m]), *earlier.rate(answers)))
        passed &= preserved(hits)
        for ref, _ in comparisons():
            diffs.extend(
                prior.differences(name, fit.SAFE, ref, fit.SAFE, hits, teacher, groups)
            )
    costs = [
        row(m, f"{doc['seconds']:.2f}", f"{sum(doc['buffers'].values()):.2f}")
        for m, doc in docs.items()
    ]
    return [
        FREE
        + f" Evidence {'passed' if passed else 'failed'} the arithmetic check against Guide. Each student generated its own work. Four requires both instruction directions on both premises. Twelve requires all codes too. The original file repeated every answer and work sequence.",
        "",
        *table("Panel/File/Answers/Less/At least/Four/Twelve/Tokens/Limits", rows, 2),
        *prior.diagnosis(diffs),
        "Generation time for both panels and reported buffers.",
        "",
        *table("File/Seconds/MiB", costs, 1),
    ]


def comparisons():
    for m in (fit.ZERO, fit.GUIDE, fit.QUESTION, fit.REVERSE):
        yield m, fit.SAFE


def recovered(hits):
    search, reading = hits[fit.SAFE]
    return all(search > hits[m][0] for m, _ in comparisons()) and all(
        reading >= hits[m][1] for m in (fit.ZERO, fit.GUIDE)
    )


def failures(exp, arms, pairs):
    stage = exp.stage(exp.TOOLS).t
    panel = exp.experiment().panel(exp.TOOLS)
    goal = mm.entry.dense_report.teacher()[1]["search"]
    paths = {}
    for m in arms:
        hits, _ = stage.tool_checked(m)
        paths[m] = mm.entry.tools.route.stages(panel.marker(m, exp.TOOLS), hits)
        if not goal <= paths[m].keys():
            raise ValueError("Search cases changed")
    rows = []
    for a, b in pairs:
        for label, left, right in (("gained", a, b), ("lost", b, a)):
            counts = Counter(
                paths[left][i]
                for i in goal
                if paths[right][i] == "success" and paths[left][i] != "success"
            )
            n = sum(counts.values())
            rows.append(
                row(
                    a,
                    b,
                    label,
                    n,
                    counts["source"],
                    counts["verdict"],
                    n - counts["source"] - counts["verdict"],
                )
            )
    return [
        "First error on teacher searches whose outcome changed. For a gain, the error belongs to the earlier file. For a loss, it belongs to the later one.",
        "",
        *table("From/To/Change/Count/Wrong source/Wrong verdict/Other", rows, 3),
    ]


def repeated():
    first = tools.t.stage(tools.t.TOOLS).t
    new = t.stage(t.TOOLS).t
    goal = mm.entry.dense_report.teacher()[1]["search"]
    scores = []
    for m in (fit.ZERO, fit.GUIDE, fit.SAFE):
        now, doc = new.tool_checked(m)
        if m != fit.SAFE:
            original, before = first.tool_checked(m)
            if original != now or any(
                doc["data"][part]["rows"] != before["data"][part]["rows"]
                for part in ("first", "second")
            ):
                raise ValueError("Changed serving control")
        scores.append(now["search"] & goal)
    zero, guide, evidence = scores
    return [
        f"Zero and Guide repeated all their earlier search and reading records exactly. Of {len(zero - guide)} teacher searches Guide lost from Zero, Evidence regained {len((zero - guide) & evidence)}. It kept {len((guide - zero) & evidence)} of Guide’s {len(guide - zero)} new successes. Among the {len(zero & guide)} searches both earlier files completed, Evidence lost {len((zero & guide) - evidence)}. It added {len(evidence - (zero | guide))} that neither completed.",
        "",
    ]


def actions():
    z = t.parent.isolate(mm)
    z.d = t.d
    z.comparisons = comparisons
    z.s = SimpleNamespace(REFS=("joint7",))
    z.trial = SimpleNamespace(
        PRIMARY=t.parent.source.PRIMARY,
        TOOLS=t.TOOLS,
        experiment=t.experiment,
        prior=SimpleNamespace(prior=t.parent.source),
    )
    lines = []
    for name in t.PANELS[:-1]:
        model = t.stage(name)
        if not model.marker(t.c.RESET).is_file():
            continue
        model.checked(t.c.RESET)
        qs, teacher, docs = mm.old.references(name)
        docs.update({m: model.checked(m) for m in t.ARMS})
        lines.extend(z.scores(name, qs, teacher, docs)[0])
    results, hits = z.tools()
    lines.extend(results)
    if hits is not None:
        lines.extend(failures(t, t.ARMS, comparisons()))
        lines.extend(repeated())
        lines.extend(
            [
                f"Evidence {'passed' if recovered(hits) else 'failed'} the search and reading check. This comparison reuses the earlier simulated research suite.",
                "",
            ]
        )
    return [ACTION, "", *lines] if lines else []


def report():
    if not fit.READY.is_file():
        return []
    lines = fit_rows(fit.checked(verify=True))
    if list(tools.milestones())[-1].is_file():
        pair = fit.ZERO, fit.GUIDE
        lines.extend(failures(tools.t, pair, [pair]))
    return lines + fixed() + independent() + actions()
