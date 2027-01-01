"""Keep the weight edit, local reconstruction, and generation tests separate."""

from types import SimpleNamespace

import dense_scale_context_trial as trial
import dense_scale_minimax_report as mm
from dense_channel_report import table
from followups import row

d, source, c = trial.d, trial.source, trial.c
TITLE = "**Can the edit be made quieter on evidence without losing the gains?**"


BASE = trial.previous.d.SOURCE


def comparisons():
    yield d.ZERO, d.COPY
    for m in d.EDITS:
        yield d.ZERO, m
        yield d.COPY, m
    for m in (d.FLIP, d.SCALE, d.QUESTION):
        yield m, d.QUIET


def reporter():
    z = d.j.d.previous.isolate(mm)
    z.comparisons = comparisons
    z.trial = SimpleNamespace(
        PRIMARY=source.PRIMARY,
        TOOLS=trial.TOOLS,
        experiment=trial.experiment,
        prior=SimpleNamespace(prior=source),
    )
    z.s = SimpleNamespace(REFS=(BASE,))
    z.d = d
    return z


def local():
    fitted = d.checked(verify=True)
    held = d.tested()
    n, unique, rank = fitted["span"]
    profiles = []
    for label, panel in [("train", fitted["metrics"]), *held["metrics"].items()]:
        profiles.extend(row(label, m, *(f"{v:.6g}" for v in panel[m])) for m in d.ON)
    cost = []
    for m in d.ON:
        changed = fitted["drift"].get(m, (0, 0))
        info = fitted["refs"].get(m) or d.d.checked()["refs"][m]
        cost.append(
            row(
                m,
                info["parameters"],
                info["bytes"],
                *(
                    f"{v:.6g}"
                    for v in (
                        fitted["questions"][m],
                        fitted["evidence"][m],
                        held["evidence"][m],
                        *changed,
                    )
                ),
            )
        )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-we-protect-the-search-history-without-changing-the-fitted-interaction). Evidence fits every position in 384 training histories. Mirror reverses the displacement from Copy. Scalar multiplies Copy by "
        + f"{fitted['scalar']:.6f} to match the training evidence response. Question fits the same objective on 288 training questions.",
        "",
        f"Only the twelve new input directions can move. The {n:,} protected positions contain {unique:,} distinct vectors spanning {rank:,} directions. Q and Train are response energies on training questions and evidence relative to Copy. Held uses 384 histories with separate subjects. Each history receives equal weight. Solve and Stored measure squared deviation from Copy on protected inputs relative to Copy energy before and after writing half precision weights.",
        "",
        *table("File/Parameters/Bytes/Q/Train/Held/Solve/Stored", cost, 1),
        "Interaction diagnostics on fixed inputs. Error is unexplained interaction energy divided by the Copy target energy. Output measures the predicted interaction. The last four columns use the same scale to show changes outside the target.",
        "",
        *table("Panel/File/Error/Output/Mean/Premise/Instruction/Earlier", profiles, 2),
    ]


def decisions(name, z):
    panel = trial.stage(name)
    if not panel.marker(c.RESET).is_file():
        return [], None, None
    parent = trial.previous.stage(name)
    baseline = source.stage(name)
    for view in (panel, parent, baseline):
        view.checked(c.RESET)
    qs, teacher, docs = mm.old.references(name)
    docs[BASE] = baseline.checked(BASE)
    docs.update({m: panel.checked(m) for m in d.ARMS})
    same = all(
        parent.checked(m)[k] == docs[m][k]
        for m in (d.ZERO, d.COPY)
        for k in ("tokens", "rows")
    )
    rows, kept = z.scores(name, qs, teacher, docs)
    hits = None
    if name in source.PRIMARY:
        hits = {
            m: (*counts, mm.pairs.profile(qs, docs[m]["rows"])[0]["right"])
            for m, counts in kept.items()
        }
    return rows, hits, same


def tools(z):
    rows, scores = z.tools()
    if scores is None:
        return [], None, None
    a, b = (v.stage(trial.TOOLS).t for v in (trial, trial.previous))
    same = True
    for m in (d.COPY, d.ZERO):
        first, second = (y.tool_checked(m)[1]["data"] for y in (a, b))
        same &= all(first[k]["rows"] == second[k]["rows"] for k in ("first", "second"))
    return rows, scores, same


def passes(energy, draws, actions, controls):
    if len(draws) != 2 or len(controls) != 5 or None in controls:
        raise ValueError("Missing controls")
    z, m, k = d.ZERO, d.QUIET, d.COPY
    return (
        all(controls)
        and energy[m] < min(energy[k], energy[d.FLIP])
        and all(
            x[m][0] >= x[z][0]
            and x[m][1] >= x[k][1]
            and x[m][1] > x[z][1]
            and x[m][2] >= x[k][2]
            for x in draws
        )
        and actions[m][0] > actions[k][0]
        and all(a >= b for a, b in zip(actions[m], actions[z], strict=True))
    )


def report():
    if not d.HELD.is_file():
        return []
    rows = local()
    z = reporter()
    draws, controls = [], []
    for name in trial.MODES:
        if name == trial.TOOLS:
            lines, actions, same = tools(z)
        else:
            lines, hits, same = decisions(name, z)
            if hits is not None:
                draws.append(hits)
        rows.extend(lines)
        controls.append(same)
        if same is not None:
            status = "matched" if same else "failed to match"
            rows.extend(
                [
                    f"On {name}, the two reference files {status} the earlier replies exactly as a pair.",
                    "",
                ]
            )
    if None not in controls:
        status = (
            "passed"
            if passes(d.tested()["evidence"], draws, actions, controls)
            else "failed"
        )
        rows.extend(
            [
                f"Evidence {status} the combined test on the development panels. The fresh questions were excluded.",
                "",
            ]
        )
    return rows
