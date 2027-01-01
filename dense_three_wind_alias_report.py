"""Score the sensitivity of the shared wind results to the catalog name syntax."""

import re

import dense_three_topic_report as study
from dense_channel_report import table
from followups import row

TITLE = "**Did the airport name format affect teacher retention?**"


def milestones():
    yield study.teacher.DEST
    yield study.trial.marker(study.fit.RESET, study.trial.WIND)


def catalog(text):
    # No roster or question is available to this function.
    match = re.fullmatch(r"FACT ([^\s]+) airport", text.strip())
    return "FACT " + match[1] if match else text


def score(rows, qs):
    literal = study.success(rows, qs)
    alternate = study.success([(catalog(s), done) for s, done in rows], qs)
    if literal - alternate or any(
        qs[i]["gold"].split()[0] != "FACT" for i in alternate - literal
    ):
        raise ValueError("Catalog check altered an unrelated answer")
    return literal, alternate


def report():
    if not all(p.is_file() for p in milestones()):
        return []
    qs = study.teacher.exam()
    t = study.trial
    t.checked(study.fit.RESET, panel=t.WIND)
    rows = [
        (text, end) for _, text, _, end in study.teacher.reference().checked()["rows"]
    ]
    original, normalized = score(rows, qs)
    per_task = []
    tallies = []
    indices = [set(range(i, len(qs), 10)) for i in range(10)]
    groups = {
        "Catalog": set.union(*indices[:3]),
        "Month": indices[3] | indices[4] | indices[6],
        "Verdict": indices[5] | indices[7] | indices[8] | indices[9],
    }
    if any(
        {i for i, q in enumerate(qs) if q["gold"].split()[0] in actions} != subset
        for actions, subset in zip(
            ({"FACT"}, {"WEB"}, {"YES", "NO"}), groups.values(), strict=True
        )
    ):
        raise ValueError("Changed request type")
    for name in ("120B", *t.ORDERS[t.WIND][:-1]):
        if name == "120B":
            exact, alt = original, normalized
        else:
            items = t.checked(name, panel=t.WIND)[0]
            exact, alt = score([(s, tokens[-1] == 2) for tokens, s in items], qs)
        tallies.append(
            row(
                name,
                len(exact),
                len(original & exact),
                len(alt - exact),
                len(alt),
                len(normalized & alt),
                len(normalized - alt),
                len(alt - normalized),
            )
        )
        for label, subset in groups.items():
            per_task.append(
                row(
                    name,
                    label,
                    len(subset),
                    len(exact & subset),
                    len(alt & subset),
                    len(normalized & alt & subset),
                )
            )
    return [
        TITLE
        + " The 480 histories share 12 subjects. The original exact score is unchanged. In a separate analysis after inspecting errors, strip the trailing word “airport” only from a finished FACT command with one name and that exact suffix. Apply this to every model before comparing with the target. An incorrect name still fails. This measures sensitivity to command syntax. The tool was never invoked on the alternate spelling.",
        "",
        '<a id="did-the-airport-name-format-affect-teacher-retention"></a>',
        "",
        "Shared counts the same successes as the teacher. Extra counts additional correct commands under the alternate rule. Missed and Student only use that same rule.",
        "",
        *table(
            "Model/Exact/Shared exact/Extra/Alternate/Shared alternate/Missed/Student only",
            tallies,
            1,
        ),
        "Complete replies by type. Shared uses the alternate rule for both models.",
        "",
        *table("Model/Task/Cases/Exact/Alternate/Shared", per_task, 2),
    ]
