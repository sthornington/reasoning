"""Report comparisons at a fixed search endpoint and check paired replays."""

import dense_finish_context as c
from followups import row

t = c.t


def adjudicate(catalog, rows):
    panels = c.panels()
    data = catalog["runs"][t.e.STATIC][t.FIRST]["data"]
    total = disagree = 0
    for q, (text, length, done) in zip(c.cases(), rows, strict=True):
        if q["form"] != c.FORMS[0]:
            continue
        old = data[("first", "second")[q["panel"]]]["rows"][q["pos"]]
        if old["uid"] != q["uid"]:
            raise ValueError("Unmatched history")
        calls = old["actions"]
        if (
            len(calls) < 3
            or tuple(calls[0][:2]) != ("facts", q["name"])
            or tuple(calls[1][:2]) != ("web", q["month"])
        ):
            continue
        total += 1
        parsed = c.evidence.parse(text, done, panels[q["panel"]].book)
        disagree += list(calls[2]) != [*parsed, length]
    return total, disagree


def replay(k, arm, rows):
    setup = c.runner()
    if arm in (c.ORIGINAL, c.source.f.RESET):
        ctrl = c.source.base if k == c.WIDE else c.teach.deploy.stages(23)[0]
        args = k, t.TRANSFER
    else:
        ctrl = setup.runner(k)
        args = k, arm, t.TRANSFER
    if not ctrl.marker(*args).is_file():
        return None
    return adjudicate(ctrl.checked(*args)[1]["catalog"], rows)


def counts(scores):
    base = scores[c.FORMS[0]]["solved"]
    for form in c.FORMS:
        hit = scores[form]
        good = hit["solved"]
        yes = hit["positive"]
        if len(yes) != 48 or hit["positive"] != scores[c.FORMS[0]]["positive"]:
            raise ValueError("Changed question")
        yield (
            form,
            len(hit["yes"]),
            len(hit["submitted"] - hit["yes"]),
            len(hit["cited"]),
            len(good & yes),
            len(good - yes),
            len(good),
            len(hit["groups"]),
            len(good - base),
            len(base - good),
        )


def report():
    study = c.runner()
    outcomes, checks, loss, cost = [], [], [], []
    teacher = {}
    for name in (c.TEACHER, *study.ARMS):
        if not study.marker(name).is_file():
            continue
        cfg, data, scores = study.experiment().checked(name)
        if name == c.TEACHER:
            teacher = scores
            entries = [(f"120B {key}", z) for key, z in teacher.items()]
        else:
            k, arm = study.ARMS[name]
            history = replay(k, arm, data["trials"][t.FIRST]["rows"])
            if history is not None:
                checks.append(row(name, *history))
            entries = [(name, scores[t.FIRST])]
            for order, rec in data["trials"].items():
                cost.append(
                    row(
                        name,
                        order,
                        cfg["parameters"],
                        cfg["bytes"],
                        f"{sum(data['buffers'].values()):.2f}",
                        rec["tokens"],
                        f"{rec['seconds']:.2f}",
                    )
                )
        for label, hit in entries:
            outcomes.extend(row(label, *values) for values in counts(hit))
            if name == c.TEACHER:
                continue
            for cap, ref in teacher.items():
                for form in c.FORMS:
                    correct = ref[form]["solved"]
                    loss.append(
                        row(
                            name,
                            form,
                            cap,
                            len(correct),
                            len(correct - hit[form]["solved"]),
                        )
                    )
    if not outcomes:
        return []
    result = [
        "**What changes a decision after the right calls?** [Replay the last action](ACTIVATIONS.md#why-does-a-correct-search-still-end-with-yes) on 96 known questions after supplying both lookups. Sentence uses the question template seen during training. Cards removed drops the two irrelevant cards. Both combines these changes. Gained and Lost compare with the unchanged final history on the same file. A group requires all four decisions on an exhibit. This is a reading test.",
        "",
        "| File | Context | YES | NO | Cited | Right YES /48 | Right NO /48 | Both right /96 | Groups /24 | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *outcomes,
        "",
    ]
    if checks:
        result.extend(
            [
                "Compare the original context with the same file's autonomous searches where both requests succeeded. A change in action, argument or generated token count breaks the match. Interpret changes to the context only for rows with zero mismatches.",
                "",
                "| File | Reached | Mismatches |",
                "|---|---:|---:|",
                *checks,
                "",
            ]
        )
    if loss:
        result.extend(
            [
                "| File | Context | Budget | Teacher correct | Missed |",
                "|---|---|---:|---:|---:|",
                *loss,
                "",
            ]
        )
    if cost:
        result.extend(
            [
                "| File | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
                "|---|---|---:|---:|---:|---:|---:|",
                *cost,
                "",
            ]
        )
    return result
