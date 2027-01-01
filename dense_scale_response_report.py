"""Compare first-order estimates, actual interventions and unassisted deployments."""

import math
from types import SimpleNamespace

import dense_scale_minimax_report as mm
import dense_scale_response_trial as trial
from dense_channel_report import table
from followups import row

d, source, c = trial.d, trial.source, trial.c
probe, s = d.probe, d.solve
BASE = probe.d.SOURCE
TITLE = "**Can the larger teacher choose a better orientation for the same twelve directions?**"


def comparisons():
    yield d.ZERO, d.REF
    for m in (d.ZERO, d.COPY, d.REF, s.LOCAL, s.MIX, s.OPP):
        yield m, s.AIM
    for m in (s.LOCAL, s.MIX, s.OPP):
        yield d.REF, m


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


def measured(qs, truth, records, arm):
    correct = full = 0
    groups = {}
    cumulative = loss = 0.0
    for q, y, r in zip(qs, truth, records, strict=True):
        line = r[arm]
        yes, no = probe.d.a.SYMBOLS[q.code]
        signed = y * (line[yes] - line[no])
        loss += max(0, -signed) + math.log1p(math.exp(-abs(signed)))
        cumulative += signed
        correct += int(signed > 0)
        full += int(line[10] == probe.tr.c.trace.x.TARGETS[yes if y > 0 else no])
        groups.setdefault((q.group, q.code), []).append(signed > 0)
    if len(groups) != 72 or any(len(v) != 4 for v in groups.values()):
        raise ValueError("Wrong training panel")
    return [
        correct,
        sum(all(v) for v in groups.values()),
        cumulative / len(qs),
        loss / len(qs),
        full,
    ]


def linear_pass(axes):
    return all(
        error < 1 and 2 * right > n
        for mode in ("evidence", "random")
        for error, _, right, n in axes[mode][:2]
    )


def local():
    data = d.checked(verify=True)
    rec = d.tested()
    qs = probe.tr.questions("train")
    truth = s.labels(qs)
    step = probe.prepared()["step"]
    linear = []
    for name, items in data["axes"].items():
        for direction, (error, similar, hit, n) in zip(
            ("forward", "reverse", "half difference"), items, strict=True
        ):
            linear.append(
                row(name, direction, f"{error:.5f}", f"{similar:.5f}", hit, n)
            )
    files = []
    for name in d.EDITED:
        ref = data["refs"][name]
        votes, score, condition = data["fit"].get(name, ("–", None, None))
        files.append(
            row(
                name,
                ref["parameters"],
                ref["bytes"],
                votes,
                f"{score:.5f}" if score is not None else "–",
                f"{condition:.6g}" if condition is not None else "–",
                *(f"{x:.6g}" for x in data["errors"][name]),
            )
        )
    trained = []
    for arm, m in [(0, BASE), *enumerate(s.DIAGNOSTIC, 2)]:
        if arm:
            derivative, right, all4, mean, loss = data["predictions"][m]
            trained.append(
                row(
                    m,
                    "predicted",
                    f"{derivative:.4f}",
                    right,
                    all4,
                    f"{mean:.5f}",
                    f"{loss:.5f}",
                    "–",
                )
            )
        right, all4, mean, loss, wins = measured(qs, truth, rec, arm)
        trained.append(
            row(m, "measured", "–", right, all4, f"{mean:.5f}", f"{loss:.5f}", wins)
        )
    linear_result = "passed" if linear_pass(data["axes"]) else "failed"
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-120b-decisions-aim-a-fixed-correction-through-the-last-three-layers). Aim uses the local 120B model’s 288 reserved training replies. Selfaim uses the two-choice preference of the original Joint model. Shuffle permutes the teacher's votes within each answer code. Opposite negates Aim. All four rotate the Evidence correction within the same output space.",
        "",
        f"On the Joint model we moved the final state after layer 22 along each axis by {step:.6f} in each direction. We used central differences to predict changes in the difference between the two requested scores for three additional combinations. Error is squared prediction error divided by measured squared change. Correct counts strict sign matches. The check on forward and reverse changes for Evidence and random directions {linear_result}.",
        "",
        *table("Combination/Direction/Error/Cosine/Correct/Asked", linear, 2),
        "Votes counts training targets matching the teacher. Optimum is the maximum summed first-order decrease in the chosen loss. Ratio divides the smallest singular value of the objective matrix by the largest. The last two columns measure relative rounding of the input map and the largest fractional change of response length over the 288 training questions.",
        "",
        *table(
            "File/Parameters/Bytes/Votes/Optimum/Ratio/Map error/Length error", files, 1
        ),
        "Training diagnostics only. Predicted uses the local score change. Measured substitutes the stored correction at the last prompt position alone and runs the remaining layers. First order is the summed expected decrease in the teacher objective. Right and Sets compare the two legal scores. Margin and binary loss are means. Winner requires the teacher's symbol to beat the full vocabulary on the first token.",
        "",
        *table("File/Method/First order/Right/Sets/Margin/Loss/Winner", trained, 2),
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
        for m in d.REFERENCES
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


def passes(draws, actions, controls):
    if len(draws) != 2 or len(controls) != 5 or None in controls:
        raise ValueError("Incomplete comparison")
    m = s.AIM
    return (
        all(controls)
        and all(
            x[m][1] > max(x[k][1] for k in (d.REF, s.LOCAL, s.MIX, s.OPP))
            and x[m][1] >= x[d.COPY][1]
            and all(x[m][i] >= x[d.REF][i] for i in (0, 2))
            for x in draws
        )
        and all(
            actions[m][i] >= max(actions[d.ZERO][i], actions[d.REF][i])
            for i in range(2)
        )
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
                    f"On {name}, the three reference files {status} the earlier replies exactly on all three files.",
                    "",
                ]
            )
    if None not in controls:
        status = "passed" if passes(draws, actions, controls) else "failed"
        rows.extend(
            [
                f"Aim {status} the combined test on the development panels. The fresh questions were excluded.",
                "",
            ]
        )
    return rows
