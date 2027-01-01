"""Teacher search and reading retention for a choice learned on arithmetic work."""

from types import SimpleNamespace

import dense_scale_minimax_report as mm
import dense_scale_verdict_tools as t

TITLE = "**Did the teacher correction change searches?**"


def comparisons():
    for m in (t.fit.ZERO, t.fit.TIE):
        yield m, t.fit.TEACH


def milestones():
    for name in t.PANELS[:-1]:
        yield t.stage(name).marker(t.c.RESET)
    yield t.experiment().panel(t.TOOLS).marker(t.c.RESET, t.TOOLS)


def report():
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
        kept = all(
            x >= y for x, y in zip(hits[t.fit.TEACH], hits[t.fit.ZERO], strict=True)
        )
        lines.extend(
            [
                "Guide matched or exceeded Zero's counts on both tasks."
                if kept
                else "Guide lost ground against Zero on at least one task.",
                "",
            ]
        )
    if not lines:
        return []
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-changing-the-proposal-cost-searches). Initial and Repeat use earlier question panels with a direct answer and no supplied work. The autonomous research control uses the same simulated sources and reading tasks for each model.",
        "",
        *lines,
    ]
