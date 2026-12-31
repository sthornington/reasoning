"""Compare complete decisions lost on the previous task, station gains and searches."""

from types import SimpleNamespace

import dense_clutter_report as clutter
import dense_preserve_trial as trial
import dense_station_report as station
from followups import row

fit, forecast, t = trial.fit, trial.forecast, trial.t
START = "**Can protecting earlier verdicts prevent interference?**"


def endpoints(before, after):
    old, solved = before
    now, done = after
    if not (solved <= old and done <= now):
        raise ValueError("Decision counted without reaching evidence")
    shared = old & now
    gained = (done - solved) & shared
    lost = (solved - done) & shared
    return [
        len(shared),
        len(now - old),
        len(old - now),
        len(gained),
        len(lost),
        len(done - old),
        len(solved - now),
    ]


def histories(data):
    groups = data["runs"][t.e.STATIC]
    if set(groups) != {"first", "reverse"}:
        raise ValueError("Missing generation order")

    def indexed(order):
        source = groups[order]["data"]
        return {
            (tag, record["uid"]): record["actions"]
            for tag in ("first", "second")
            for record in source[tag]["rows"]
        }

    before = indexed("first")
    if len(before) != 240 or before != indexed("reverse"):
        raise ValueError("Unstable request histories")
    return before


def searches(runners=None):
    if runners is None:
        runners = (trial.original, trial.driver())
    rows, exact = [], []
    for k in fit.FILES:
        base = None
        for runner in runners:
            study = runner.stage(k)
            if not any(
                study.marker(k, a, t.TRANSFER).is_file() for a in runner.fit.ARMS
            ):
                continue
            for arm in (study.joint, *runner.fit.ARMS):
                if arm == study.joint:
                    if base is not None:
                        continue
                    run = study.action
                elif study.marker(k, arm, t.TRANSFER).is_file():
                    run = study
                else:
                    continue
                data = run.checked(k, arm, t.TRANSFER)[1]["catalog"]
                reached, solved, _ = clutter.ends(data)
                first, both, _, _, _, sent, yes, cited, right = clutter.margin.chain(
                    data
                )
                if both != len(reached) or right != len(solved):
                    raise ValueError("Unmatched searches")
                trace = histories(data)
                if arm == study.joint:
                    base = reached, solved
                    original = trace
                if trace.keys() != original.keys():
                    raise ValueError("Different search or reading questions")
                label = (
                    "protected reload"
                    if arm == fit.RESET and runner.fit is fit
                    else arm
                )
                same = sum(trace[q] == steps for q, steps in original.items())
                exact.append(row(k, label, same, len(trace) - same))
                rows.append(
                    row(
                        k,
                        label,
                        first,
                        both,
                        sent,
                        yes,
                        cited,
                        right,
                        *endpoints(base, (reached, solved)),
                    )
                )
    if not rows:
        return []
    return [
        "**Did a changed answer follow the same two correct requests?** On the 96 searches requiring both calls, Both counts correct searches for a card and then its measurement. Shared compares with Joint. New and Missing count changed access to evidence. Gained and Lost count changes in complete decisions on shared histories only. The last two counts are correct decisions on new and missing histories respectively.",
        "",
        "| File | Rule | Card | Both | Submitted | YES | Cited | Right | Shared | New | Missing | Gained | Lost | Right on new | Right on missing |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Same counts identical action sequences across all 192 searches and 48 reading controls, checked in both orders.",
        "",
        "| File | Rule | Same /240 | Changed |",
        "|---|---|---:|---:|",
        *exact,
        "",
    ]


def old_items(run, k, arm):
    stage = run.stage(k)
    study = stage.action if arm == stage.joint else stage
    checked = study.checked(k, arm, t.BOUND)[2]
    return station.requests.scores(t.BOUND, checked)["comparisons"][0]


def joint_check(original, prior, protected, reflected):
    old, depth = original
    previous = len(prior[1]) - len(depth)
    gain = len(protected[1]) - len(depth)
    losses = [len(old - v[0]) for v in (prior, protected, reflected)]
    fewer = losses[1] < min(losses[0], losses[2])
    retained = previous > 0 and 4 * gain >= 3 * previous
    return [
        len(old),
        *losses,
        len(depth),
        previous,
        gain,
        len(reflected[1]) - len(depth),
        "yes" if fewer and retained else "no",
    ]


def comparisons():
    lines = []
    for k in fit.FILES:
        for prior, saved, mock in zip(
            forecast.ARMS[:2], fit.RULES[:2], fit.RULES[2:], strict=True
        ):
            records = []
            for run, arm in (
                (trial.original, trial.check.JOINT),
                (trial.original, prior),
                (trial.driver(), saved),
                (trial.driver(), mock),
            ):
                panel = run.paired(True)
                name = f"{k}-{arm}"
                if not panel.marker(name).is_file():
                    break
                depth = panel.experiment().checked(name)[2][t.FIRST]["solved"]
                records.append((old_items(run, k, arm), depth))
            if len(records) == 4:
                lines.append(row(k, prior, *joint_check(*records)))
    if not lines:
        return []
    return [
        "**Predeclared joint check.** For each target, compare the original edit, protection and reflection in that order. Losses count the same previously correct comparisons missed out of the 80 earlier questions. Gains are net changes from Joint on 384 complete station answers. Pass requires strictly fewer losses than both controls and at least three quarters of the original positive gain.",
        "",
        "| Layout | Target | Joint /80 | Original losses | Protected losses | Reflected losses | Joint /384 | Original gain | Protected gain | Reflected gain | Pass |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *lines,
        "",
    ]


def report():
    earlier, forecasts, controls = [], [], []
    run = trial.driver()
    for k in fit.FILES:
        if not forecast.marker(k).is_file():
            continue
        doc = forecast.checked(k)
        edits = fit.checked(k)["edits"]
        for arm in forecast.ARMS:
            flips, maximum, rms = doc["earlier"][arm]
            earlier.append(row(k, arm, flips, f"{maximum:.6f}", f"{rms:.6f}"))
            if arm in edits:
                edit = edits[arm]
                forecasts.append(
                    row(
                        k,
                        arm,
                        edit["parameters"],
                        edit["bytes"],
                        edit["right"],
                        f"{edit['guard']:.6f}",
                        *forecast.stats(doc["predicted"][arm]),
                    )
                )
        study = run.stage(k)
        for panel in t.PANELS:
            controls.extend(
                v.replace(
                    "after the tool correction", "in the decision protection test"
                )
                for v in station.requests.runs(panel, study)
            )
        broad = fit.cap.parent.isolated(station.actions)
        broad.request = SimpleNamespace(f=study.f, trial=study)
        controls.extend(
            v.replace(
                "after correcting tool choices", "in the decision protection test"
            )
            for v in broad.unrelated(study.stages()[1], True)
        )
    if not earlier:
        return searches()
    comparison = fit.cap.parent.isolated(station)
    comparison.run, comparison.fit = run, fit
    comparison.forecast = SimpleNamespace(
        marker=forecast.marker, checked=lambda k: forecast.checked(k)["predicted"]
    )
    return [
        START
        + " [Protect 480 initial decisions](ACTIVATIONS.md#can-we-teach-a-comparison-without-moving-earlier-decisions) on eight earlier training exhibits. Keep fits verified answers. Keep-wide fits Wide's scores. Reflect and Reflect-wide use the same targets with sign-reflected protection directions. Direct and Distill had no extra protection. Flips counts sign changes in the YES minus NO margin from the serialized rank terms. Maximum and RMS report the absolute maximum and root mean square change. These are training histories.",
        "",
        "| Layout | Rule | Flips /480 | Maximum | RMS |",
        "|---|---|---:|---:|---:|",
        *earlier,
        "",
        "The first accuracy column uses the twelve fitting stations. Guard measures the original 3,296 protected histories. The final columns predict first verdicts on twelve different stations using the exported factors. These predictions exclude generation of citations.",
        "",
        "| Layout | Rule | Parameters | Bytes | Fit /384 | Guard | YES | Right /384 | Conflict /96 | Equal /96 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *forecasts,
        "",
        *comparisons(),
        *(
            line.replace("Direct only", "Keep only")
            .replace("Distill only", "Keep-wide only")
            .replace("Direct extra", "Keep extra")
            .replace("Distill extra", "Keep-wide extra")
            for line in comparison.actual()
        ),
        *searches(),
        *controls,
        *(
            station.response.pair_table(comparison.combined(False))
            if any(w.marker.is_file() for w in run.paired_jobs(False))
            else []
        ),
    ]
