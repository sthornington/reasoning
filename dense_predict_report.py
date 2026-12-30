"""Aggregate selection, replicated teacher effects and independent deployment tests."""

from statistics import mean

import dense_interior_report as r
import dense_predict_check as check
import dense_predict_pool as pool
import dense_predict_trial as trial
from followups import row

m, f, fit, a = check.m, check.f, check.fit, trial.a
t, c, s = a.t, a.c, a.s


def screen():
    data = m.checked()
    layer, mode = data["winner"]
    lines = [
        "### Which student layer predicts teacher activations on an unfamiliar task?",
        "",
        "The [cross-domain test](ACTIVATIONS.md#can-the-student-predict-the-interaction-from-one-prompt-at-another-layer) used 128 fitting prompts. For each column we trained on the other three families. Each entry is squared prediction error divided by squared target length on the omitted family. Predicting no change gives one. Lower is better. The target is the teacher’s interaction in the eight directions at block 66. RMS scales each input channel by its usual activity on the protected histories before fitting.",
        "",
        f"Layer {layer} with {mode} inputs won among {len(data['rows'])} candidates by mean error. The winner benefits from selection. Each prediction uses just one prompt. The eight teacher coordinates and the other three variants are available during training and for analysis only.",
        "",
        "| Layer | Inputs | Arithmetic | Logic | Evidence | Lookup | Mean |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    if t.c.DOMAINS != ("balance", "logic", "evidence", "lookup"):
        raise ValueError("Changed family order")
    for i, method, scores in data["rows"]:
        lines.append(row(i, method, *[f"{v:.4f}" for v in (*scores, mean(scores))]))
    lines.append("")
    if not check.DONE.exists():
        return lines
    diag = check.checked()
    lines.extend(
        [
            "The next table checks the exported adapter on earlier development questions. Original used raw layer 20 inputs. Selected uses the winning configuration. The first four percentages partition the squared length of that file’s prediction. The final three columns compare the complete prediction with the teacher interaction after alignment at the same layer. A cosine of one means perfect direction. A scale of one means equal lengths. Near-zero teacher interactions make the relative error on irrelevant changes especially sensitive.",
            "",
            "| File | Set | Shared | First clue | Second clue | Interaction | Cosine | Scale | Relative squared error |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key in check.KINDS:
        for name in t.SPLITS:
            z = diag[key][name]
            lines.append(
                row(
                    key,
                    name,
                    *[f"{100 * v:.2f}%" for v in z[:4]],
                    *[f"{v:.4f}" for v in z[6:]],
                )
            )
    return [*lines, ""]


def multiple():
    if not pool.DONE.exists():
        return []
    results = pool.checked()
    lines = [
        "### Did combining layers improve the single-question prediction?",
        "",
        "These [multiple-layer comparisons](ACTIVATIONS.md#do-several-student-layers-agree-on-the-signal-in-one-prompt) use full precision fits before export. Each held-out family and each earlier development wording is scored against predicting no change, which gives one. Three uses layers 20, 23 and 25. Last8 uses layers 18 through 25. Mean averages the individual predictions and joint fits all inputs together. No weight changes are applied.",
        "",
        "| Method | Arithmetic | Logic | Evidence | Lookup | Held-out mean | Earlier first | Earlier second |",
        "|---|" + "---:|" * 7,
    ]
    for key, z in results.items():
        lines.append(row(key, *[f"{v:.4f}" for v in (*z["omitted"], *pool.score(z))]))
    passed = ", ".join(pool.passing(results)) or "none"
    lines.extend(
        [
            "",
            f"Methods beating both individual layers and predicting no change on the mean and each earlier wording were {passed}.",
            "",
        ]
    )
    return lines


def teacher():
    lines = [
        "### Did the teacher still use the eight directions on the new questions?",
        "",
        "There are 128 fresh questions per wording. Each repeat captures the intact teacher, removes the eight directions, removes a shuffled version of the same length in a separate run, and replays the unmodified teacher. The second repeat reverses intervention order. Drop measures the fall in mean score favoring the right answer. Drift is the largest absolute difference between the unmodified comparisons. The ordinary column counts correct decisions during replay.",
        "",
        "| Wording | Repeat | Ordinary | Captured | Remove eight | Scrambled | Drop | Scrambled drop | Drift |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cfg = a.config()
    refs = []
    domains = []
    for name, items in c.cases().items():
        record = a.checked(cfg, name)
        runs = record["runs"]
        refs.append(runs[0][s.REPLAY])
        _, drift = r.noise(items, runs)
        for j, run in enumerate(runs, 1):
            for domain in t.c.DOMAINS:
                ix = [i for i, q in enumerate(items) if q.domain == domain]
                _, right, groups, _ = r.stats(items, run[s.REPLAY], ix)
                domains.append(row(name, j, domain, len(right), len(groups)))
            obs = {k: r.stats(items, z, range(len(items))) for k, z in run.items()}
            drops = [obs[s.OPEN][0] - obs[k][0] for k in (t.CORE, t.RANDOM)]
            lines.append(
                row(
                    name,
                    j,
                    *[len(obs[k][1]) for k in (s.REPLAY, s.OPEN, t.CORE, t.RANDOM)],
                    *[f"{v:.4f}" for v in (*drops, drift)],
                )
            )
    return [
        *lines,
        "",
        "| Wording | Ordinary run | Family | Right /32 | Groups /8 |",
        "|---|---:|---|---:|---:|",
        *domains,
        "",
    ], refs


def gate(pairs):
    if len(pairs) != 2:
        return False
    for reference, hits in pairs:
        new = hits[f.TRANSFER]
        if not reference <= new or any(
            len(new) <= len(hits[k]) for k in (f.BASE, trial.PRIOR, f.SHUFFLE)
        ):
            return False
    return True


def scores(refs):
    info = fit.checked()["solo"]
    costs = []
    tests = {}
    for key in trial.ORDER:
        if not trial.marker(key).is_file():
            break
        data = trial.verified(key)
        meta = (
            f.checked()["files"][f.TRANSFER]
            if key == trial.PRIOR
            else info.get(key, {})
        )
        tests[key] = [z[0] - z[1] for _, _, z in data["rows"]]
        costs.append(
            row(
                key,
                f"{meta.get('params', 0):,}",
                f"{meta.get('bytes', 0):,}",
                f"{data['seconds']:.2f}",
            )
        )
    lines = [
        "### Did choosing the site by prediction improve independent decisions?",
        "",
        "The new panels come first. Earlier first, earlier second and irrelevant are development checks. Compact is the baseline. Eight is the selected edit. Score, shuffle and reverse use the same layer. Layer20 is the prior edit. Kept and missed use the teacher’s first ordinary run. Gained and lost compare with Compact. Flips count inconsistent decisions after an irrelevant change.",
        "",
        "| File | Added parameters | Added bytes | Seconds for 576 decisions including load |",
        "|---|---:|---:|---:|",
        *costs,
        "",
    ]
    old = t.panels()
    cfg = t.config(old)
    refs = [
        *refs,
        *[t.checked(cfg, old, k)["runs"][0][s.REPLAY] for k in (t.A, t.B, t.NULL)],
    ]
    pairs = []
    comparisons = []
    start = 0
    names = ("Fresh first", "Fresh second", "Earlier first", "Earlier second", t.NULL)
    for j, (name, batch, ref) in enumerate(
        zip(names, trial.panels(), refs, strict=True)
    ):
        part = {k: z[start : start + len(batch)] for k, z in tests.items()}
        start += len(batch)
        rows, _ = r.student_panel(name, batch, ref, part)
        lines.extend(
            [
                f"| {name} | Domain | Right | Gained | Lost | Groups | Kept | Missed | Missed groups | Flips |",
                "|---|---|" + "---:|" * 8,
                *rows,
                "",
            ]
        )
        if j < 2:
            ix = range(len(batch))
            if trial.RESET in tests:
                comparisons.extend(
                    r.interval_row(
                        name, "Eight minus " + k, batch, part[f.TRANSFER], part[k]
                    )
                    for k in (f.BASE, trial.PRIOR, f.SHUFFLE, f.SCORE)
                )
            pairs.append(
                (
                    r.stats(batch, ref, ix)[1],
                    {k: r.stats(batch, v, ix)[1] for k, v in part.items()},
                )
            )
    if trial.RESET in tests:
        outcome = "passed" if gate(pairs) else "failed"
        lines.extend(
            [
                f"The selected edit {outcome} the independent decision test. Each fresh wording requires retaining all teacher successes and beating Compact, Layer20 and Shuffle. Reloading the unmodified file reproduced all 576 original scores.",
                "",
            ]
        )
    if comparisons:
        lines.extend(r.uncertainty(comparisons))
    return lines


def tools(reference):
    original = trial.tool.checked(trial.tool.RESET)
    lines = [
        "### How many tool successes did the selected layer keep?",
        "",
        "These are independent searches with a 24-token limit per student action and a separate reading control. The teacher had more time. Gains and losses compare with the original tool adapter. Missed counts reference successes absent from that student. Pad adds empty columns at the chosen layer.",
        "",
        "| File | Searches /192 | Gained | Lost | Missed | Readings /48 | Gained | Lost | Missed |",
        "|---|" + "---:|" * 8,
    ]
    for key in ("original", *trial.TOOLS):
        if key != "original" and not trial.marker(key, True).is_file():
            break
        result = original if key == "original" else trial.checked(key)
        entries = []
        for mode in ("search", "reading"):
            current, baseline = result[mode], original[mode]
            entries.extend(
                [
                    len(current),
                    len(current - baseline),
                    len(baseline - current),
                    len(reference[mode] - current),
                ]
            )
        lines.append(row(key, *entries))
    if trial.marker(trial.tool.RESET, True).is_file():
        lines.extend(
            [
                "",
                "Restoring the original tool adapter reproduced every original action.",
            ]
        )
    return [*lines, ""]


def report(reference):
    if not m.DONE.exists():
        return []
    lines = screen()
    lines.extend(multiple())
    if a.DONE.exists():
        a.complete()
        results, refs = teacher()
        lines.extend(results)
        if trial.marker(trial.BASE).exists():
            lines.extend(scores(refs))
    if trial.marker(trial.TOOLS[0], True).exists():
        lines.extend(tools(reference()[1]))
    return lines
