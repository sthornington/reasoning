"""Report fixed-cost score transfers, selective responses and game failure modes."""

from functools import cache
from statistics import fmean
from types import SimpleNamespace

import dense_action_report as actions
import dense_clutter_report as contexts
import dense_parcel_check as parcels
import dense_rebalance_trial as original
import dense_request_report as requests
import dense_response_reference as reference
import dense_response_trial as run
import rule_sequence_games as games
from followups import row

fit, t = run.fit, run.t
START = "**Does the wider student's comparison transfer?**"


def pair_hits(record):
    solved = record["solved"]
    return {(i, s, a) for i, d, s, a in solved if d == -1 and (i, 1, s, a) in solved}


def pair_table(stage, parcel=False):
    results, retained = [], []
    experiment = stage.experiment()

    @cache
    def checked(name):
        return experiment.checked(name)

    memo = SimpleNamespace(checked=checked)
    proxy = SimpleNamespace(
        ARMS=stage.ARMS, marker=stage.marker, experiment=lambda: memo
    )
    pages = contexts.fresh(proxy)
    if not pages:
        return []
    if parcel:
        pages = [
            v.replace(
                "Can the weight change handle new exhibits?",
                "Do the same files handle package masses?",
            )
            .replace(
                "ACTIVATIONS.md#does-the-response-repair-survive-new-exhibits",
                "ACTIVATIONS.md#can-we-transfer-how-a-decision-changes-with-the-evidence",
            )
            .replace("exhibit", "parcel")
            if not v.startswith("|")
            else v
            for v in pages
        ]
    for name, (k, arm) in stage.ARMS.items():
        if not stage.marker(name).is_file():
            continue
        for form in run.check.training.FORMS:
            ref = checked(f"{k}-{run.check.JOINT}")[2][t.FIRST][form]
            now = checked(name)[2][t.FIRST][form]
            old, after = pair_hits(ref), pair_hits(now)
            if k != fit.cap.WIDE:
                for source in (reference.NAME, run.check.TEACHER):
                    if not stage.marker(source).is_file():
                        continue
                    for mode, refdata in checked(source)[2].items():
                        if source == reference.NAME and mode != t.FIRST:
                            continue
                        target = pair_hits(refdata[form])
                        retained.append(
                            row(
                                name,
                                form,
                                "Wide Joint"
                                if source == reference.NAME
                                else "120B " + mode,
                                len(target),
                                len(after & target),
                                len(target - after),
                                len(after - target),
                                len((after - old) & target),
                                len((old - after) & target),
                            )
                        )
            if len(after) != contexts.differences(now)[2]:
                raise ValueError("Inconsistent matched decisions")
            results.append(
                row(
                    name,
                    form,
                    len(after),
                    len(after - old),
                    len(old - after),
                    contexts.interval(old, after, 12),
                )
            )
    if results:
        pages.extend(
            [
                "Require two fully correct answers when the measured value crosses the cutoff. Invalid answers fail the pair. Changes are relative to Joint on that layout. The 95% interval for net pairs resamples the 12 items with all their variants.",
                "",
                "| Deployment | Records | Correct pairs /48 | Gained | Lost | Net interval |",
                "|---|---|---:|---:|---:|---:|",
                *results,
                "",
            ]
        )
    if retained:
        pages.extend(
            [
                "Count the reference model’s successful pairs, those kept or missed by the compact file and additional pairs only the compact file solved. Gained and Lost are changes relative to the compact Joint file on the reference model’s successes.",
                "",
                "| Deployment | Records | Reference | Pairs | Kept | Missed | Extra | Gained | Lost |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
                *retained,
                "",
            ]
        )
    return pages


def game_stats(data, layouts):
    records = data["games"]
    exact, spaced = games.match(records, layouts)
    permutations = sum(
        len(z["moves"]) == 2
        and z["done"]
        and sorted(z.get("final", "").replace(" ", "")) == sorted(keys)
        for z, (keys, _, _) in zip(records, layouts, strict=True)
    )
    return [
        sum(v["done"] for v in data["rows"]),
        sum(len(v["moves"]) == 2 for v in records),
        len(exact),
        len(spaced),
        permutations,
    ]


def game_rows():
    _, play = original.stages(23)
    ready = [k for k in play.pack.KEYS if play.marker(k).is_file()]
    if not ready:
        return []
    ds = play.h.f.dataset()
    rows = []
    for k in (play.pack.WIDE, *ready):
        _, _, records = play.checked(k, ds)
        for order in play.p.ORDERS:
            layouts = [ds[0][1][i] for i in play.b.indices(order)[1]]
            rows.append(row(k, order, *game_stats(records[order], layouts)))
    return [
        "**Did the narrowed file finish its reasoning?** These runs precede the answer training. Count completions on all 224 prompts and games with two legal tests. Keep exact wins separate from wins allowing spaces between letters. The last column counts permutations of the right three buttons in any order after removing spaces.",
        "",
        "| Deployment | Order | Completed | Two tests /24 | Won | Allow spaces | Permutation |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    metrics, fit_rows, tests = [], [], []
    for k in (*fit.FILES, fit.cap.WIDE):
        if not fit.cap.stage(k).marker(k).exists():
            continue
        records = fit.cap.check(k)["records"][: fit.cap.PRIMARY]
        truth = fit.labels()
        for i, form in enumerate(run.check.training.FORMS):
            ids = range(160 * i, 160 * (i + 1))
            margins = fit.base.margins(records)
            signed = [margins[j] * truth[j] for j in ids]
            metrics.append(
                row(
                    k,
                    form,
                    sum(s > 0 for s in signed),
                    f"{fmean(margins[j] for j in ids):.3f}",
                    f"{fmean(signed):.3f}",
                )
            )
        if k == fit.cap.WIDE or not fit.marker(k).exists():
            continue
        cfg = fit.checked(k)
        for a, v in cfg["edits"].items():
            fit_rows.append(
                row(
                    k,
                    a,
                    *v["right"],
                    *(
                        f"{v[key]:.6f}"
                        for key in ("guard", "drift", "rounding", "rmse")
                    ),
                )
            )
        study = run.stage(k)
        for panel in t.PANELS:
            tests.extend(
                v.replace(
                    "after the tool correction", "after transferring the comparison"
                )
                for v in requests.runs(panel, study)
            )
        score = fit.cap.parent.isolated(actions)
        score.request = SimpleNamespace(f=study.f, trial=study)
        tests.extend(
            v.replace(
                "after correcting tool choices", "after transferring the comparison"
            )
            for v in score.unrelated(study.stages()[1], True)
        )
    if not fit_rows:
        return []
    return [
        START
        + " [Separate the change in verdict from a constant bias](ACTIVATIONS.md#can-we-transfer-how-a-decision-changes-with-the-evidence) on each of eight training exhibits. Count the correct score signs out of 160, the mean YES minus NO score and its mean after reversing the sign on negative targets. The wider donor also received the earlier teacher training.",
        "",
        "| File | Records | Right | Mean | Signed mean |",
        "|---|---|---:|---:|---:|",
        *metrics,
        "",
        "Interaction centers each exhibit and transfers the donor interaction. Center subtracts only the mean. Opposite reverses the interaction correction. Donor copies the full margin. Signed targets a margin of three for the 120B decision. The three score counts use training features and rounded adapter factors. Guard, drift and rounding are maximum absolute score changes or errors. RMSE is the error in the targeted margin.",
        "",
        "| File | Rule | Original | Cards | Shipping | Guard | Drift | Rounding | RMSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *fit_rows,
        "",
        *game_rows(),
        *tests,
        *pair_table(reference.combined()),
        *pair_table(parcels.stage(), True),
    ]
