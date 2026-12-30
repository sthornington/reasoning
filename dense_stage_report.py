"""Matched histories and action-level controls for changing a single tied output row."""

import math
from collections import Counter
from statistics import mean

import dense_blind as b
import dense_margin as margin
import dense_prefix as prefix
import dense_stage as s
import dense_stage_fit as fit
from followups import row
from width_study import read


def trajectory(book, q, turns):
    required = [(k, b.e.keys(q)[k]) for k in b.e.NEEDS[q["need"]]]
    for j, expected in enumerate(required):
        if len(turns) <= j or tuple(turns[j][:2]) != expected:
            if j:
                return "later"
            if turns[0][0] == "answer":
                _, code, value = turns[0][1].split()
                i = q["family"] + b.N
                other = book.MONTHS[book.TOPICS[i]]
                card = book.CARDS[i].split()[-1].removesuffix(".")
                if code == card and float(value) == book.catalog[other]["magnitude"]:
                    return "decoy"
            return "first"
    last = turns[len(required)]
    if last[0] in ("facts", "web"):
        return "extra"
    if last[0] != "answer":
        return "invalid"
    y, num, val = last[1].split()
    if num != q["card"] or float(val) != book.catalog[q["month"]]["magnitude"]:
        return "citation"
    return "right" if y == b.e.target(q, book.catalog) else "verdict"


def audit(doc, books, passed):
    stages = {"search": Counter(), "reading": Counter()}
    for records, book in zip(doc["rows"], books, strict=True):
        for r, q in zip(records, book.questions, strict=True):
            if r["uid"] != q["uid"]:
                raise ValueError("Reordered retrieval")
            phase = trajectory(book, q, r["actions"])
            tag = "reading" if q["need"] == "read" else "search"
            key = (q["family"], q["above"], q["decoy"], q["signal"])
            if (phase == "right") != (key in passed[tag]):
                raise ValueError("Outcome disagrees with action score")
            stages[tag][phase] += 1
    return stages


def failure_rows(scores, mode):
    rows = []
    books = b.books(b.seal()["seed"])
    for k, groups in scores.items():
        rec = read(b.marker(k, mode))["data"]
        stages = audit(rec, books, groups)
        for task, counts in stages.items():
            pairs = groups[task + " pairs"]
            full = sum(other == 0 and (i, op, 1) in pairs for i, op, other in pairs)
            rows.append(
                row(
                    k,
                    task,
                    *(
                        counts[name]
                        for name in (
                            "decoy",
                            "first",
                            "later",
                            "extra",
                            "invalid",
                            "citation",
                            "verdict",
                            "right",
                        )
                    ),
                    full,
                )
            )
    return [
        "We count one outcome per task at the first failure. Decoy means answering immediately with the unrelated card and measurement. Other first covers all remaining incorrect initial requests. Later means the second request failed. Extra includes requesting a record on a reading. Invalid means the final action after the correct calls was missing or malformed. Citation includes all wrong numeric fields. Verdict means the numbers were right and the decision was wrong. All four requires correct responses under both values of both records for a fixed exhibit and question direction.",
        "",
        "| File | Task | Decoy | Other first | Later | Extra | Invalid | Citation | Verdict | Correct /64 | All four /16 |",
        "|---|---|" + "---:|" * 9,
        *rows,
        "",
    ]


def observations(k):
    s.checked(k)
    raw = s.trace(k).read_bytes()
    cap = s.gpu.f.CAPTURE
    if cap.size != 4 * (s.DIM + 4):
        raise ValueError("Wrong activation stride")
    return [cap.unpack_from(raw, i * cap.size) for i in range(2 * s.COUNT)]


def prediction(x, delta=0):
    yes, no, other, value = x[-4:]
    scores = {s.data.YES: yes, s.data.NO: no + delta, int(other): value}
    if len(scores) != 3 or int(other) != other:
        raise ValueError("Invalid external competitor")
    return max(scores, key=scores.get)


def shift(x, changes):
    return sum(x[i] * direction * scale for i, direction, scale in changes)


def indirect(base, actual, changes):
    """Measure the effect on unchanged scores and the interaction with changed inputs."""
    levels = []
    for x, y in zip(base, actual, strict=True):
        before = x[:-4]
        after = y[:-4]
        rel = math.dist(before, after) / math.hypot(*before)
        interaction = shift(y, changes) - shift(x, changes)
        levels.append((rel, abs(y[-4] - x[-4]), abs(interaction), int(x[-2] != y[-2])))
    return [mean(z) for z in zip(*levels, strict=True)]


def stats(base, actual, changes, rows):
    if not len(base) == len(actual) == len(rows) == s.COUNT:
        raise ValueError("Missing measured stage")
    forecast = [shift(x, changes) for x in base]
    change = [x[-3] - y[-3] for x, y in zip(actual, base, strict=True)]
    f = [prediction(r, d) for r, d in zip(base, forecast, strict=True)]
    pred = [prediction(r) for r in actual]
    orig = [prediction(r) for r in base]
    correct = {i for i, (_, y) in enumerate(rows) if pred[i] == y}
    previous = {i for i, (_, y) in enumerate(rows) if orig[i] == y}
    result = {}
    for name, sl in s.GROUPS.items():
        group = set(range(sl.start, sl.stop))
        result[name] = (
            len(group),
            len(correct & group),
            len((correct - previous) & group),
            len((previous - correct) & group),
            sum(f[i] == pred[i] for i in group),
            *(
                f"{val:.4f}"
                for val in (
                    mean(forecast[sl]),
                    mean(change[sl]),
                    mean(abs(change[i]) for i in group),
                    mean(abs(change[i] - forecast[i]) for i in group),
                )
            ),
        )
    result["pairs"] = sum(
        i in correct and i + 2 in correct for i in range(64) if i % 4 < 2
    )
    return result


def paired_effect(base, actual, changes, rows):
    """Measure separation, shared bias and the number of forecast errors."""
    if not len(base) == len(actual) == len(rows) == s.COUNT:
        raise ValueError("Missing decision histories")

    def difference(x):
        return x[-3] - x[-4]

    moves = [difference(y) - difference(x) for x, y in zip(base, actual, strict=True)]
    separation, middle, correct = [], [], []
    for i in range(64):
        if i % 4 >= 2:
            continue
        n, p = (i, i + 2) if rows[i][1] == s.data.NO else (i + 2, i)
        if (rows[n][1], rows[p][1]) != (s.data.NO, s.data.YES):
            raise ValueError("Unpaired observations")
        separation.append(moves[n] - moves[p])
        middle.append(abs(moves[n] + moves[p]) / 2)
        correct.append(difference(actual[n]) > difference(actual[p]))
    forecast = [prediction(x, shift(x, changes)) for x in base]
    expected = [prediction(x) for x in base]
    measured = [prediction(x) for x in actual]
    return (
        sum(correct),
        mean(separation),
        mean(middle),
        max(middle),
        sum(a != b for a, b in zip(expected, measured, strict=True)),
        sum(a != b for a, b in zip(forecast, measured, strict=True)),
    )


def projected_effect(base, changes, rows):
    """Freeze the input representation and change only the output logit of NO."""
    projected = [(x[-4], x[-3] + shift(x, changes), x[-2], x[-1]) for x in base]
    return paired_effect(base, projected, changes, rows)


def report():
    if not s.marker(s.UNIFORM).is_file():
        return []
    baseline = observations(s.UNIFORM)
    lines = series(baseline, s.ARMS, s.RESET, fit, s.FIT)
    if margin.FIT.is_file():
        lines.extend(series(baseline, margin.ARMS, margin.RESET, margin, margin.FIT))
    lines.extend(prefix.report(baseline))
    return lines


def series(baseline, arms, reset, experiment, manifest):
    summary = []
    effects = []
    sensitivity = []
    deployments = []
    changes = {s.UNIFORM: [], reset: []}
    if manifest.is_file():
        files = experiment.records()
        changes.update(files["changes"])
        for k in arms:
            info = files["files"][k]
            deployments.append(
                row(
                    k,
                    len(changes[k]),
                    f"{sum(step**2 for _, _, step in changes[k]) ** 0.5:.6f}",
                    f"{info['bytes']:,}",
                    f"{info['parameters']:,}",
                )
            )
    groups = s.panels()
    for k in (s.UNIFORM, *arms, reset):
        if not s.marker(k).is_file():
            continue
        obs = baseline if k == s.UNIFORM else observations(k)
        for split, rows in enumerate(groups):
            label = "Fit" if split == 0 else "Check"
            a = slice(s.COUNT * split, s.COUNT * (split + 1))
            counts = stats(baseline[a], obs[a], changes[k], rows)
            ordered, gain, center, peak, changed, missed = paired_effect(
                baseline[a], obs[a], changes[k], rows
            )
            forecast = projected_effect(baseline[a], changes[k], rows)
            sensitivity.append(
                row(
                    k,
                    label,
                    forecast[0],
                    ordered,
                    f"{forecast[1]:+.4f}",
                    f"{gain:+.4f}",
                    f"{center:.4f}",
                    f"{peak:.4f}",
                    changed,
                    missed,
                )
            )
            for name in s.GROUPS:
                if k in arms:
                    part = s.GROUPS[name]
                    rel, yes, cross, rival = indirect(
                        baseline[a][part], obs[a][part], changes[k]
                    )
                    effects.append(
                        row(
                            k,
                            label,
                            name,
                            f"{rel:.3%}",
                            f"{yes:.4f}",
                            f"{cross:.4f}",
                            f"{rival:.2%}",
                        )
                    )
                summary.append(
                    row(
                        k,
                        label,
                        name,
                        *counts[name],
                        counts["pairs"] if name == "verdict" else "—",
                    )
                )
    lines = [
        "### Can one tied row change verdicts while preserving lookups?",
        "",
        "We [captured the last normalized state](ACTIVATIONS.md#can-the-no-row-distinguish-when-to-answer) at the start of each request and verdict and just before the first card digit. The adapter stays on. Lookup scores require the correct kind of tool. Citation scores require only the first card digit after a supplied correct verdict. Only the independent tests evaluate complete generated requests and answers.",
        "",
    ]
    method = "Guided targets the verdict only. Flat targets all stages. Matched moves the same signed amounts at other coordinates with identical scales. Reverse negates the guided edit."
    if experiment is margin:
        lines = [
            "### Can a margin constraint protect each correct decision?",
            "",
            "We [fitted the weaker answer in each pair](ACTIVATIONS.md#can-the-weakest-answer-improve-without-displacing-a-correct-request). The second set and the original search tasks were already known when we designed this follow-up. Only the first set entered the fit. The scoring and baseline are identical to the preceding study.",
            "",
        ]
        method = "Protected keeps at least 75% of each protected lead in the forecast. Centered also limits the shared shift across each pair to 0.50. Free removes both constraints. Matched relocates the signed steps of Centered at the same scales. Reverse negates them."
    if deployments:
        lines.extend(
            [
                method
                + " Each edit changes only the row for NO. Deployment costs below exclude the common adapter of 1,476,960 bytes and 737,280 parameters.",
                "",
                "| File | Codes changed | Change in row, L2 norm | Bytes | Parameters |",
                "|---|---:|---:|---:|---:|",
                *deployments,
                "",
            ]
        )
    lines.extend(
        [
            "Gains and losses compare with uniform compression. Predicted counts agreement between forecasting the winning token from the unedited activation and running the complete file. Forecast and Observed are mean changes to the NO logit. Absolute is the mean absolute observed shift. Error is the mean absolute discrepancy between the two shifts. Pairs require correct verdicts for both requested values at a fixed distractor value.",
            "",
            "| File | Split | Stage | Trials | Correct | Gained | Lost | Predicted | Forecast | Observed | Absolute | Error | Pairs /32 |",
            "|---|---|---|" + "---:|" * 10,
            *summary,
            "",
        ]
    )
    lines.extend(
        [
            "Ordered counts pairs where NO gains relative to YES when the requested observation changes to require NO. Separation is the mean change in this gap after editing. Forecast holds the original activation fixed and changes just the score of NO. Measured values use the reloaded file. Midpoint is the absolute movement common to both observations, averaged over pairs. Maximum is the largest such movement. Changed counts first tokens that differ from the unedited model across all three stages. Missed counts disagreements between the activation forecast and the reloaded file.",
            "",
            "| File | Split | Forecast ordered /32 | Ordered /32 | Forecast separation | Separation | Midpoint | Maximum | Changed /176 | Missed /176 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *sensitivity,
            "",
        ]
    )
    if effects:
        lines.extend(
            [
                "The NO row also encodes a token in every instruction. State change is the Euclidean distance between final normalized activations divided by the original length and averaged over histories. YES shift measures absolute logit movement for an untouched output row. Interaction measures how much evaluating the same weight change on the new activation alters the predicted logit shift, in absolute value. It excludes runtime rounding. Rival change counts how often a different token led among all other options after setting YES and NO aside.",
                "",
                "| File | Split | Stage | State change | YES shift | Interaction | Rival change |",
                "|---|---|---|---:|---:|---:|---:|",
                *effects,
                "",
            ]
        )
    if s.marker(reset).is_file():
        lines.extend(
            [
                "Reloading uniform compression after all edits reproduced every captured vector and score exactly.",
                "",
            ]
        )
    return lines
