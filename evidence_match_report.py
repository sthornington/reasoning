"""Aggregate causal exchanges, weight edits and independent free generations."""

from statistics import mean

import evidence_gain as gain
import evidence_match as e
import evidence_match_live as live
import evidence_weight as w
import gain_routes as routes
from followups import row


def exchanges(data):
    rows = []
    for mode in e.MODES:
        ids = data["sites"][mode]
        splits = [
            [e.effects(data[key]["layers"][str(i)]) for i in ids]
            for key in ("fit", "check")
        ]
        for n, layer in enumerate(ids):
            effects = [mean(v) for split in splits for v in split[n]]
            rows.append(row(mode.title(), layer, *(f"{v:+.4f}" for v in effects)))
        effects = [
            mean(mean(pair[j]) for pair in split) for split in splits for j in (0, 1)
        ]
        rows.append(row(mode.title(), "Mean", *(f"{v:+.4f}" for v in effects)))
    return rows


def edits(data):
    rows = []
    for k in w.FREE:
        fit, check = (v["all"] for v in data["losses"][k])
        match, miss = [
            mean(
                v
                for i, v in enumerate(check[: 4 * e.QUADS])
                if (i % 4 in (0, 3)) == wanted
            )
            for wanted in (True, False)
        ]
        metrics = [*map(mean, data["contrast"][k]), mean(fit), mean(check), match, miss]
        rows.append(row(w.m.ALL[k], *(f"{v:.4f}" for v in metrics)))
    return [
        "### Did the matching signal survive a direct weight edit?",
        "",
        "Starting from All tokens chosen, we [changed 12,288 entries per file](ACTIVATIONS.md#can-a-comparison-of-four-evidence-states-guide-a-weight-edit) at fixed size. Record contrast rewards a switch between a web call and a verdict at the selected layers. Record replies trains on the same full replies at those layers without the extra term. Record quiet uses the extra term at the control layers. All three files passed reload and restoration checks.",
        "",
        "Higher contrast means the first token separates the two situations more strongly. Lower loss means greater probability of the reference tokens given the preceding correct tokens, averaged within replies and then across replies. The two final columns split the 48 crossed check prompts by whether the record matches.",
        "",
        "| File | Fit contrast | Check contrast | Fit loss | Check loss | Match loss | Mismatch loss |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def gains(data):
    rows = []
    shift = data["offset"]
    for k in (gain.PARENT, None, *w.m.GAIN):
        count, size = data["edits"].get(k, (0, 0))
        label = w.m.ALL[k] if k else "Offset only"
        for split, values in zip(
            ("Fit", "Check"), data["margins"][k or gain.PARENT], strict=True
        ):
            correction = 0 if k else shift
            gaps = [v + correction for v in values[: gain.N]]
            a, b, c = gain.calls(gaps)
            mean_gap = mean(gaps)
            delta = mean(v if i % 4 in (1, 2) else -v for i, v in enumerate(gaps))
            rows.append(
                row(
                    label,
                    split,
                    count,
                    f"{size:.2%}",
                    f"{mean_gap:+.3f}",
                    f"{delta:+.3f}",
                    a,
                    b,
                    c,
                    sum(v + correction < 0 for v in values[60:72]),
                )
            )
    return [
        "### Can the last normalization recover evidence matching?",
        "",
        "We [changed only the final normalization gains](ACTIVATIONS.md#can-the-last-normalization-correct-a-tendency-to-search-too-often) of Record replies. Each file keeps the original parameter count and byte size. The three fits use the same activations, controls and regularization. Conditional gain targets a web call only when the record is unrelated. Common gain requests the same change for all 48 crossed prompts. Shuffled gain randomly reassigns the conditional changes among those prompts.",
        "",
        f"We compare only WEB with the higher of YES and NO. Mean is the average web advantage. Contrast is half the difference in that advantage between mismatches and matches. Offset only adds {shift:+.3f} to WEB without modifying any weights, chosen on the fit prompts. Four requires the right action type in all four cases. Stop checks if a verdict beats WEB after a successful lookup. These measures exclude competing tokens and cannot establish a correct verdict or command. RMS gives the root mean square relative change to the 3,072 gains.",
        "",
        "| File | Group | Gains changed | RMS | Mean | Contrast | Verdict /24 | Web /24 | Four /12 | Stop /12 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def routed(data):
    rows = []
    for k in (routes.PARENT, *w.m.ROUTES):
        count, size = data["edits"].get(k, (0, 0))
        for label, side in zip(("Fit", "Check"), data["results"][k], strict=True):
            rows.append(
                row(w.m.ALL[k], label, count, f"{size:.2%}", *routes.scores(side))
            )
    return [
        "### Does the model choose the right tool when all tokens compete?",
        "",
        "We [included the database request](ACTIVATIONS.md#does-accounting-for-the-database-request-close-the-first-action-gap) in the last normalization fit, starting from Common gain. Card conditional suppresses a database call when the requested card is already present and encourages it when missing. Card common uses one mean change. Card shuffled reassigns the changes at random.",
        "",
        "The winning first token competes against the full vocabulary in the reconstructed model. Verdict counts either YES or NO on matching records, even when the polarity is wrong. Four requires all four action types to be right within one display and comparison direction. Missing requires a database opening and Stop requires a verdict after a correct retrieval. Other counts winners outside the four opening classes on the 72 tool prompts. Only the free responses and independent trials below check complete commands.",
        "",
        "| File | Group | Gains changed | RMS | Verdict /24 | Web /24 | Four /12 | Missing /12 | Stop /12 | Other /72 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def transfer():
    import record_transfer as t

    if not t.d.DONE.exists():
        return []
    donor = t.d.checked()
    model = "Unedited 14B"
    panels = {model: donor["panels"]}
    edits = []
    if t.DONE.exists():
        result = t.checked()
        panels.update({w.m.ALL[k]: v for k, v in result["panels"].items()})
        for k in w.m.RECORD:
            errors = result["errors"][k]
            info = result["files"][k]
            edits.append(
                row(
                    w.m.ALL[k],
                    f"{info['parameters']:,}",
                    f"{info['bytes']:,}",
                    f"{t.COUNT * w.m.f.HIDDEN:,}",
                    *(f"{v:.3f}" for v in errors),
                )
            )
    inter, activation = [], []
    for name, results in panels.items():
        for split, p, ref in zip(
            ("Fit", "Check"), results, donor["panels"], strict=True
        ):
            z = p["contrast"]
            if "both" in p:
                inter.append(
                    row(
                        name,
                        split,
                        *(
                            f"{mean(p[k]):+.3f}"
                            for k in ("contrast", "name", "record", "both")
                        ),
                        *(
                            sum(a > b for a, b in zip(p[k], z, strict=True))
                            for k in ("name", "record")
                        ),
                    )
                )
            mae = mean(abs(x - y) for x, y in zip(z, ref["contrast"], strict=True))
            activation.append(
                row(
                    name,
                    split,
                    f"{mean(z):+.3f}",
                    f"{mae:.3f}",
                    *routes.scores(p["actions"]),
                )
            )
    lines = [
        "### Can the final projection learn the 14B search decision?",
        "",
        "The [transfer experiment](ACTIVATIONS.md#can-a-14b-decision-about-stale-evidence-transfer-to-the-239b-file) compares WEB with the strongest of FACT, YES and NO. We use both initial spacing variants for each action. Contrast is the average logit gap with the wrong record minus that with the right one. A positive value favors refreshing the wrong record. Each group contains twelve sets of four from six related exhibits.",
        "",
        "Each swap replaces only the final feed-forward output at the last prompt position. The donor prompt has a different requested name, a different record, or both. The final two columns count how often a single swap increased the contrast relative to the original among twelve sets.",
        "",
        "| Model | Group | Original | Swap name | Swap record | Swap both | Name higher | Record higher |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *inter,
        "",
        "Error is the mean absolute difference from the 14B contrast, measured per set. The other counts use the winning first token over the entire vocabulary. Verdict accepts either YES or NO on matching records. Four requires the right type on all four prompts. Missing requires a database request for the missing card. Stop requires a verdict after a lookup. Other counts openings outside those four action types. The [free response check](reports/cognition.md#can-the-file-give-the-entire-response-without-a-hint) requires the complete correct response.",
        "",
        "| Model | Group | Contrast | Error | Verdict /24 | Web /24 | Four /12 | Missing /12 | Stop /12 | Other /72 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *activation,
        "",
    ]
    if edits:
        lines += [
            "The three exports start from Common gain and change four three-bit levels per output row of the last feed-forward projection. We target only the WEB opening with a leading space. Fit error sums squared deviations from each file’s own requested action logit changes on 96 prompts. Predicted holds the normalization divisor fixed. Reloaded includes normalization and rounding. Files have different targets, so compare the actual behavior separately.",
            "",
            "| File | Parameters | Bytes | Levels changed | Starting error | Predicted | Reloaded |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *edits,
            "",
        ]
    return lines


def response_groups():
    import record_donor as d

    if d.DONE.exists():
        data = d.checked()
        scores = live.score(data["answers"])
        for i, group in enumerate(e.examples()):
            scores[i]["openings"] = live.openings(
                group, data["answers"][i * e.COUNT : (i + 1) * e.COUNT]
            )
        yield "Unedited 14B", scores
    for k in live.ALL:
        if live.marker(k).exists():
            yield w.m.ALL[k], live.checked(k, include_openings=True)


def responses():
    rows, actions = [], []
    for name, groups in response_groups():
        for label, v in zip(("Fit", "Check"), groups, strict=True):
            for tag, counts in zip(("Match", "Mismatch"), v["openings"], strict=True):
                actions.append(row(name, label, tag, *counts))
            rows.append(
                row(
                    name,
                    label,
                    v["match"],
                    v["miss"],
                    v["four"],
                    v["eight"],
                    *v["others"],
                )
            )
    if not rows:
        return []
    return [
        "### Can the file give the entire response without a hint?",
        "",
        "Each model generates up to 24 tokens with no reference prefix. We require the complete reference reply after stripping outer whitespace. Four requires the right verdict on both matches and the right web request on both mismatches. Eight requires all four under both comparison directions. The last four columns count separate controls. These prompts rearrange verified demonstrations. We measure independent multi-turn searches separately.",
        "",
        "| File | Group | Verdict /24 | Web /24 | Four /12 | Eight /6 | Missing card /12 | After web /12 | Logic /12 | Letters /12 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "These counts use the first complete word of each generated reply. The database request competes with the web request and both verdicts. Other includes unfinished responses and unrecognized openings. The command argument can still be wrong.",
        "",
        "| File | Group | Record | FACT | WEB | YES | NO | Other |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *actions,
        "",
    ]


def report():
    import record_return

    if not e.MAP.exists():
        return []
    data = e.checked()
    fit, check = (mean(data[key]["baseline"]) for key in ("fit", "check"))
    return [
        "### Do activations distinguish a matching record?",
        "",
        "We [varied the requested name and the available record independently](ACTIVATIONS.md#does-a-layer-distinguish-the-requested-month-from-the-displayed-one). A match calls for a verdict. A mismatch calls for a web request. Each group contains 12 sets of four prompts built from six shared exhibits. The check group uses different exhibits. Related sets share evidence, so the counts are descriptive.",
        "",
        f"The unmodified 2.39B parent had a mean first-token contrast of {fit:.4f} on the selection group and {check:.4f} on the check group. We exchanged the final prompt position’s feed-forward output at one layer at a time. Each entry gives the contrast after swapping both inputs minus the contrast after swapping just the name or just the record. Positive values mean a one-input swap disrupted the distinction more. The mean averages separate interventions. Layer numbers start at zero.",
        "",
        "| Group | Layer | Fit name | Fit record | Check name | Check record |",
        "|---|---:|---:|---:|---:|---:|",
        *exchanges(data),
        "",
        *(edits(w.checked()) if w.DONE.exists() else []),
        *(gains(gain.checked()) if gain.DONE.exists() else []),
        *(routed(routes.checked()) if routes.DONE.exists() else []),
        *transfer(),
        *record_return.report(),
        *responses(),
    ]
