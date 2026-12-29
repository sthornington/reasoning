"""Report the weight choice, causal substitutions and free answers separately."""

from statistics import mean

import rule_rank as m
import rule_structure_report as panel
from followups import row

c, s = m.c, m.s


def grouped(rows):
    if len(rows) != 96:
        raise ValueError("Expected twelve replication families per skill")
    groups = [rows[i : i + 4] for i in range(0, len(rows), 4)]
    return [tuple(mean(v) for v in zip(*g, strict=True)) for g in groups]


def agreement(rows):
    series = grouped(rows)
    return [
        f"{mean(x * x for x, y in series):.5g}",
        f"{mean(y * y for x, y in series):.5g}",
        f"{mean((x - y) ** 2 for x, y in series):.5g}",
    ]


def extract(v, field):
    return {(form, i) for form, counts in v.items() for i in counts[field]}


def score(v, chosen, ref, field):
    trial, old, teacher = [extract(x, field) for x in (v, chosen, ref)]
    return [
        len(trial),
        len(teacher),
        len(trial & teacher),
        len((trial - old) & teacher),
        len((old - trial) & teacher),
    ]


def lost_cases(existing):
    items = []
    for student in m.STUDENTS.values():
        _, scores = c.checked(student)
        items.append(scores[m.n.FULL]["puzzles"] - scores[m.n.HALF]["puzzles"])
    result = set.intersection(*items)
    if len(result) != 1 or not result <= existing:
        raise ValueError("Changed shared loss")
    return result


def report():
    if not any(m.marker(v).exists() for v in m.STUDENTS.values()):
        return []
    choices, actual, transfer, costs = [], [], [], []
    teacher = {
        budget: panel.analyze(s.checked("teacher", budget)[0]["rows"])
        for budget in (s.SHORT, s.LONG)
    }
    for student in m.STUDENTS.values():
        if not m.marker(student).exists():
            continue
        records, edited = m.checked(student)
        old, control = c.checked(student)
        lost = lost_cases(control[m.n.FULL]["puzzles"])
        for j, site in enumerate(c.SITES):
            for k in m.ARMS:
                v = records["choices"][j][k]
                choices.append(
                    row(
                        student.name,
                        site,
                        m.NAMES[k],
                        ", ".join(str(x + 1) for x in v["indices"]),
                        f"{v['family']:.5g}",
                        f"{v['single']:.5g}",
                        *agreement(records["scan"][k][str(site)]),
                    )
                )
        ref = control[m.n.FULL]
        lead = panel.analyze(records["structure"][m.LEADING]["rows"])
        for key, k in [
            (m.ALL, m.n.FULL),
            (m.LEADING, m.n.HALF),
            (m.PAIRED, m.PAIRED),
            (m.SINGLE, m.SINGLE),
        ]:
            data = records["structure"][key]
            if k in m.FIT:
                result = records["results"][k]
                v = edited[k]
                path = m.path(student, k)
            else:
                result = old["results"][k]
                v = control[k]
                path = c.path(k, student)
            pairs = c.paired_tasks(v)
            actual.append(
                row(
                    student.name,
                    m.NAMES[key],
                    len(v["minimal"]),
                    len(ref["minimal"] - v["minimal"]),
                    len(v["reading"]),
                    len(ref["reading"] - v["reading"]),
                    len(v["puzzles"]),
                    len(lost & v["puzzles"]),
                    len(pairs["logic"]),
                    len(pairs["riddle"]),
                )
            )
            costs.append(
                row(
                    student.name,
                    m.NAMES[key],
                    f"{path.stat().st_size:,}",
                    f"{result['peak_bytes'] / 2**30:.2f}",
                    f"{result['tool_seconds']:.1f}",
                    f"{result['puzzles']['seconds']:.1f}",
                    f"{data['seconds']:.1f}",
                )
            )
            scored = panel.analyze(data["rows"])
            for budget, answers in teacher.items():
                transfer.append(
                    row(
                        student.name,
                        m.NAMES[key],
                        budget,
                        *score(scored, lead, answers, "answers"),
                        *score(scored, lead, answers, "pairs"),
                        len(panel.common(scored, "pairs")),
                        len(panel.common(scored, "sets")),
                    )
                )
    return [
        "### Do the largest four directions carry the rule change?",
        "",
        "The [rank experiment](ACTIVATIONS.md#can-small-adapter-directions-protect-a-rule-reversal) numbers the eight directions by decreasing singular value. The first two scores are the predicted squared change in the family's mean signed margin and the mean over individual questions on training. On other prompts substitute each selected rank-four layer into the rank-eight model. Compare the prediction, measurement and residual by mean squared change in the average margin of each family.",
        "",
        "| Student | Layer | Method | Directions | Family | Individual | Predicted | Measured | Error |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
        *choices,
        "",
        "Free answers use 24 tokens. Loss counts specific decisions lost from rank eight. Shared item is the one previously identified counterexample on both students. The 96 direct puzzles include 48 logic questions and 48 letter questions.",
        "",
        "| Student | Method | Search /120 | Loss | Reading /24 | Loss | Puzzles /96 | Shared item /1 | Logic pairs /24 | Letter pairs /24 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *actual,
        "",
        "Test the same 144 questions and 72 instruction pairs on the twelve structure problems. Only the teacher changes budget. Gains and losses compare with the leading four on the teacher's correct answers or pairs. Shared pairs require all three forms and Complete requires all twelve answers to one underlying problem.",
        "",
        "| Student | Method | Teacher tokens | Answers | Teacher | Kept | Gain | Loss | Pairs | Teacher | Kept | Gain | Loss | Shared pairs /24 | Complete /12 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *transfer,
        "",
        "Adapter storage excludes the native base. Peak PyTorch allocations cover the tool and puzzle evaluation with the loaded controls. Timings are batched seconds excluding loading. The two earlier files reuse their verified tool and puzzle measurements.",
        "",
        "| Student | Method | Added bytes | Peak GiB | Tool seconds | Puzzle seconds | Structure seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]
