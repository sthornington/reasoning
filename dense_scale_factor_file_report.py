"""Keep the weight edit, local reconstruction, and generation tests separate."""

from types import SimpleNamespace

import dense_scale_factor_trial as trial
import dense_scale_minimax_report as mm
from dense_channel_report import table
from followups import row

d, source, c = trial.d, trial.source, trial.c
TITLE = "**Can the last feed-forward correction work from one input alone?**"


def comparisons():
    yield "padded", d.ZERO
    yield d.SOURCE, d.ZERO
    for m in d.s.TASKS:
        yield d.ZERO, m
        yield d.ZERO, "neg" + m
        yield "neg" + m, m


def reporter():
    z = d.j.d.previous.isolate(mm)
    z.comparisons = comparisons
    z.trial = SimpleNamespace(
        PRIMARY=source.PRIMARY,
        TOOLS=trial.TOOLS,
        experiment=trial.experiment,
        prior=SimpleNamespace(prior=source),
    )
    z.s = SimpleNamespace(REFS=(d.SOURCE,))
    z.d = d
    return z


def local():
    data = d.checked(verify=True)
    refs = data["refs"]
    cost = []
    outputs = []
    guards = []
    for m, v in refs.items():
        cost.append(row(m, v["parameters"], v["bytes"]))
    for m, pair in data["guard"].items():
        for step, values in zip(("solved", "stored"), pair, strict=True):
            guards.append(row(m, step, *(f"{x:.6g}" for x in values)))
    tests = {"train": data["train"]}
    if d.HELD.is_file():
        tests.update(d.tested())
    for name, values in tests.items():
        for m, vec in values.items():
            outputs.append(row(name, m, *(f"{x:.6g}" for x in vec)))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-a-single-call-restore-a-crossed-decision-with-a-rank-twelve-change). Copy predicts the difference from the Joint 2.63B interaction to the corresponding padded interaction. Gain predicts the original Joint interaction, aiming to double it. Neg applies the opposite sign. Zero has the same rank and no new contribution. All are changes to the down adapter at layer 22.",
        "",
        *table("File/Parameters/Bytes", cost, 1),
        "Before and after half precision storage, mean squared output on each protected training set relative to the interaction. Earlier pools three nonfinal positions on questions. Evidence includes all four positions on the training evidence histories.",
        "",
        *table("File/Step/Mean/Premise/Instruction/Earlier/Evidence", guards, 2),
        "Local calculation on fixed hidden features. Error measures missing interaction energy after the update divided by original target energy. Output and each unwanted component use the same denominator. Earlier averages per position over the first, middle and penultimate inputs. Copy and Gain have different targets. Zero uses the Copy denominator.",
        "",
        *table("Panel/File/Error/Output/Mean/Premise/Instruction/Earlier", outputs, 2),
    ]


def decisions(name, z):
    view = trial.stage(name)
    if not view.marker(c.RESET).is_file():
        return [], None, None
    view.checked(c.RESET)
    old = source.stage(name)
    old.checked(c.RESET)
    qs, teacher, docs = mm.old.references(name)
    docs[d.SOURCE] = old.checked(d.SOURCE)
    docs.update({m: view.checked(m) for m in d.ARMS})
    same = docs[d.ZERO]["rows"] == docs[d.SOURCE]["rows"]
    rows, kept = z.scores(name, qs, teacher, docs)
    status = "matched" if same else "differed from"
    rows.extend(
        [f"Zero {status} the source on exact replies and completion records.", ""]
    )
    hits = None
    if name in source.PRIMARY:
        hits = {
            m: (*counts, mm.pairs.profile(qs, docs[m]["rows"])[0]["right"])
            for m, counts in kept.items()
        }
    return rows, hits, same


def tools(z):
    rows, evidence = z.tools()
    if not evidence:
        return [], None, None
    first = source.stage(trial.TOOLS).t.tool_checked(d.SOURCE)[1]["data"]
    second = trial.stage(trial.TOOLS).t.tool_checked(d.ZERO)[1]["data"]
    same = all(first[k]["rows"] == second[k]["rows"] for k in ("first", "second"))
    status = "matched" if same else "differed from"
    rows.extend([f"Zero {status} the original tool responses.", ""])
    return rows, evidence, same


def passes(draws, tools, controls, m):
    if len(draws) != 2 or m not in d.s.TASKS or len(controls) != 5:
        raise ValueError("Missing endpoints")
    return (
        all(controls)
        and all(
            x[m][0] >= x[d.ZERO][0]
            and all(x[m][i] > max(x[d.ZERO][i], x["neg" + m][i]) for i in (1, 2))
            for x in draws
        )
        and all(v >= w for v, w in zip(tools[m], tools[d.ZERO], strict=True))
    )


def report():
    if not d.READY.is_file():
        return []
    rows = local()
    z = reporter()
    draws, controls = [], []
    for name in source.MODES[:-1]:
        lines, hits, same = decisions(name, z)
        rows += lines
        if hits:
            draws.append(hits)
        controls.append(same)
    lines, evidence, same = tools(z)
    rows += lines
    controls.append(same)
    if None not in controls and evidence:
        for m in d.s.TASKS:
            status = "passed" if passes(draws, evidence, controls, m) else "failed"
            rows.extend(
                [
                    f"{m.title()} {status} the combined test on the development panels.",
                    "",
                ]
            )
    return rows
