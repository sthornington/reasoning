"""Aggregate checks of quantity dependence, including removal-only agreement."""

import dense_three_policy_tiles as t
from dense_channel_report import table
from followups import row

c, n, p = t.c, t.n, t.p
TITLE = "**Did the student compare tile counts or learn a shortcut?**"
ANCHOR = "did-the-student-compare-tile-counts-or-learn-a-shortcut"


def milestones():
    for model in n.MODELS:
        for a in c.ARMS:
            yield t.marker(model, a)
    for mode in p.ref.MODES:
        yield t.reference().marker(mode)


def summarize(rows, answers, cut):
    if len(rows) != len(answers) or len(rows) % 2:
        raise ValueError("Expected paired arithmetic")
    ok = [s == t.target(v) for s, v in zip(answers, rows, strict=True)]
    agree = sum(s == t.rule(v[2], cut) for s, v in zip(answers, rows, strict=True))
    return (
        len(rows),
        sum(ok),
        sum(a and b for a, b in zip(ok[::2], ok[1::2], strict=True)),
        sum(a != b for a, b in zip(answers[::2], answers[1::2], strict=True)),
        agree,
    )


def diagnostic(model, a, answers):
    if len(answers) != t.SIZE:
        raise ValueError("Invalid coverage")
    for j, s in enumerate(p.TEST):
        values = answers[j * t.WIDTH : (j + 1) * t.WIDTH]
        for i, name in enumerate(t.TYPES):
            ids = [k for k in range(t.WIDTH) if t.index(k) == i]
            yield row(
                model,
                a,
                s,
                name,
                *summarize(
                    [t.rows()[k] for k in ids], [values[k] for k in ids], t.fit_cut()
                ),
            )


def report():
    if not c.study().marker(n.MODELS[0], c.RESET).is_file():
        return []
    old = []
    controlled = []
    cut = t.fit_cut()
    if cut != 9:
        raise ValueError("Changed training-only cutoff")
    for split in (p.TRAIN, *p.TEST):
        examples = [t.quantities(r) for r in t.math_items(split)]
        old.append(
            row(
                "rule",
                "removed",
                split,
                *summarize(examples, [t.rule(x[2], cut) for x in examples], cut),
            )
        )
    for model in n.MODELS:
        if not c.study().marker(model, c.RESET).is_file():
            continue
        for a in c.ARMS:
            data = c.study().checked(model, a)
            if a != c.RESET:
                for split in p.TEST:
                    rows = t.math_items(split)
                    answers = dict(
                        zip(t.q.first(p.panel(split)), data[split][1], strict=True)
                    )
                    values = [answers[r.system, r.user][0] for r in rows]
                    old.append(
                        row(
                            model,
                            a,
                            split,
                            *summarize([t.quantities(r) for r in rows], values, cut),
                        )
                    )
        if not t.marker(model, c.RESET).is_file():
            continue
        for a in c.ARMS:
            values = t.checked(model, a)[0]
            if a != c.RESET:
                controlled.extend(diagnostic(model, a, values))
    for mode in p.ref.MODES:
        ref = t.reference()
        if ref.marker(mode).is_file():
            controlled.extend(diagnostic(mode, "teacher", ref.checked(mode)[0]))
    if controlled:
        controlled = (
            list(
                diagnostic("rule", "removed", [t.rule(x[2], cut) for x in t.rows()] * 2)
            )
            + controlled
        )
    columns = "/Questions/Right/Pairs/Changed/Agree"
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "The removal-only rule answers YES when at most nine tiles were removed. This simple explanation was investigated after seeing the initial scores. Only the training examples set the threshold. Pairs counts both correct, Changed counts different answers within a pair and Agree counts individual answers identical to the rule.",
        "",
        *table("Model/Weights/Panel" + columns, old, 3),
        "On the counterfactual tests, each pair changes a single number. Changing red, blue or the threshold must reverse the conclusion with the removal count fixed. The other conditions move the removal count across nine while the conclusion stays YES, switches or stays NO. Every control uses the same frozen files.",
        "",
        *table("Model/Weights/Panel/Change" + columns, controlled, 4),
    ]
