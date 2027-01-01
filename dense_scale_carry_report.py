"""Track when a lower predicted cut error survives reloading and independent decisions."""

from statistics import mean
from types import SimpleNamespace

import dense_scale_carry_trial as trial
import dense_scale_minimax_report as mm
from dense_channel_report import table
from followups import row

d, c, source, evaluation = trial.d, trial.c, trial.source, trial.evaluation
s = d.study
TITLE = "**Do cuts that cancel across layers preserve reasoning and search?**"


def comparisons():
    for n in s.CUTS:
        joint = "joint" + str(n)
        yield "padded", joint
        for m in s.METHODS:
            yield joint, m + str(n)
        for m in ("block", "signs", "last"):
            yield m + str(n), "carry" + str(n)


def reporter():
    z = d.j.d.previous.isolate(mm)
    z.comparisons = comparisons
    z.trial = SimpleNamespace(
        PRIMARY=source.PRIMARY,
        TOOLS=trial.TOOLS,
        experiment=trial.experiment,
        prior=SimpleNamespace(prior=source),
    )
    z.s = SimpleNamespace(REFS=s.REFS)
    z.d = d
    return z


def decisions(name, z):
    model = trial.stage(name)
    if not model.marker(c.RESET).is_file():
        return [], None
    prev = source.stage(name)
    for view in (model, prev):
        view.checked(c.RESET)
    qs, teacher, docs = mm.old.references(name)
    docs.update({m: prev.checked(m) for m in s.REFS})
    docs.update({m: model.checked(m) for m in d.ARMS})
    return z.scores(name, qs, teacher, docs)


def error(values):
    return mean(s.linear.profile(values))


def prediction(n, actual):
    return error(actual["carry" + str(n)]) < min(
        error(actual[m + str(n)]) for m in ("block", "signs")
    )


def passed(n, actual, draws, actions):
    if len(draws) != 2:
        raise ValueError("Missing independent decisions")
    joint, carry, block, signs, last = (
        m + str(n) for m in ("joint", "carry", "block", "signs", "last")
    )
    return (
        prediction(n, actual)
        and all(
            h[carry][0] >= h[joint][0]
            and h[carry][1] >= max(h[m][1] for m in (joint, block, signs))
            for h in draws
        )
        and any(h[carry][1] > h[joint][1] for h in draws)
        and all(a >= b for a, b in zip(actions[carry], actions[joint], strict=True))
        and actions[carry][0] > actions[last][0]
    )


def local(actual):
    fit = s.checked()
    test = s.tested()
    refs = d.previous.checked()["refs"] | d.checked(verify=True)["refs"]
    keeps = s.initial() | fit["keep"]
    sizes = []
    details = []
    for n in s.CUTS:
        joint = "joint" + str(n)
        for m in (joint, *(k + str(n) for k in s.METHODS)):
            info = refs[m]
            changed = sum(
                len(set(a) - set(b))
                for a, b in zip(keeps[joint], keeps[m], strict=True)
            )
            sizes.append(
                row(
                    m,
                    info["parameters"],
                    info["bytes"],
                    n * len(s.f.LAYERS),
                    changed,
                    fit["descent"][m][2] if m != joint else 0,
                )
            )
            for name, values in (
                ("fit", fit["errors"]),
                ("held estimate", test["errors"]),
                ("held measured", actual),
            ):
                if values is None:
                    continue
                cells = values[m]
                details.append(
                    row(
                        m,
                        name,
                        *(f"{v:.6f}" for v in [error(cells), *s.linear.profile(cells)]),
                    )
                )
    lines = [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-effects-of-physical-cuts-cancel-across-layers-and-prompt-positions). Each size holds Joint’s per-layer widths fixed. Carry allows the contributions of deleted groups in different layers to cancel. Block ignores interactions between layers. Signs reverses a seeded subset of layer signs. Last uses only the final position. Changed counts groups newly removed relative to Joint. Swaps counts all accepted exchanges, including those superseded later.",
        "",
        *table("File/Parameters/Bytes/Removed/Changed/Swaps", sizes, 1),
        "Relative squared error in the normalized input to layer 23. The mean gives equal weight to questions, premise changes, evidence and evidence changes. The fit and held estimates assume omitted writes travel unchanged through all intervening layers. Each split has 24 premise and 24 evidence pairs. The held measurement reloads the actual files and includes every upstream change. Lower error on this internal signal alone cannot establish improved reasoning.",
        "",
        *table(
            "File/Measurement/Mean/Questions/Premise change/Evidence/Evidence change",
            details,
            2,
        ),
    ]
    if actual is not None:
        lines.extend(
            [
                "The four duplicate prompts matched for each file. Inputs before the first cut matched the uncut model, and reloading it restored the full capture byte for byte.",
                "",
            ]
        )
        for n in s.CUTS:
            result = "passed" if prediction(n, actual) else "failed"
            lines.extend(
                [
                    f"Carry{n} {result} the prediction of lower measured mean error than both Block and Signs at the same size.",
                    "",
                ]
            )
    else:
        lines.extend(["The reloaded activation comparison is pending.", ""])
    return lines


def report():
    if not d.READY.is_file() or not s.TEST.is_file():
        return []
    actual = evaluation.checked()["errors"] if evaluation.READY.is_file() else None
    lines = local(actual)
    if actual is None:
        return lines
    z = reporter()
    draws = []
    for name in trial.MODES[:-1]:
        rows, kept = decisions(name, z)
        lines.extend(rows)
        if name in source.PRIMARY and kept is not None:
            draws.append(kept)
    rows, actions = z.tools()
    lines.extend(rows)
    if actions is not None and len(draws) == 2:
        for n in s.CUTS:
            result = "passed" if passed(n, actual, draws, actions) else "failed"
            lines.extend(
                [
                    f"Carry{n} {result} the combined comparison on the reserved activations, two development draws, search and reading. These are familiar task families with a shorter student budget.",
                    "",
                ]
            )
    else:
        lines.extend(
            ["The independent reasoning and tool comparisons are incomplete.", ""]
        )
    return lines
