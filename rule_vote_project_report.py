"""Aggregate scores for the late projection. Keep per-request states and replies local."""

import rule_vote_project_eval as e
from followups import row
from width_study import read

p, h = e.p, e.h


def predictions(scores):
    labels = [y for x, y in h.d.pos.inputs()]
    return {
        i
        for i, (m, y) in enumerate(zip(scores, labels, strict=True))
        if (m > 0) == (y == h.v.YES)
    }


def complete_groups(correct, indices):
    # Every included station has all three subjects and all twelve variations.
    return {
        i
        for i in {k // 12 for k in indices}
        if set(range(12 * i, 12 * i + 12)) <= correct
    }


def forecast_rows(record, scores):
    outputs = []
    for s in p.STUDIES:
        prior = predictions(scores[s.PARENT])
        for k in (s.PARENT, *s.ARMS):
            current = predictions(scores[k])
            info = p.parent(s) if k == s.PARENT else record["files"][k]
            outputs.append(
                row(
                    k,
                    f"{info['parameters']:,}",
                    f"{info['bytes']:,}",
                    info.get("calibration", "—"),
                    len(current),
                    len(current - prior),
                    len(prior - current),
                    len(complete_groups(current, range(864))),
                    *(sum(i % 36 // 12 == x for i in current) for x in range(3)),
                )
            )
    return outputs


def trial_metrics(raw, indices, questions, forecast):
    correct = set()
    decisions = set()
    error = []
    agree = 0
    for i, (tokens, text, logits) in zip(indices, raw, strict=True):
        expected = questions[i][1]
        if h.fin.grade([text, len(tokens), tokens[-1] == 2], expected, 24) == "correct":
            correct.add(i)
        if tokens[0] == h.u.cross.r.s.VOTE[expected[0]]:
            decisions.add(i)
        error.append(abs(h.d.f.margin(logits) - forecast[i]))
        agree += tokens[0] == (h.v.YES if forecast[i] > 0 else h.v.NO)
    return correct, decisions, agree, sum(error) / len(indices)


def repeated_verdicts(raw):
    choices = {h.v.YES, h.v.NO}
    return {
        j
        for j, (tokens, _, _) in enumerate(raw)
        if tokens[0] in choices and any(t in choices for t in tokens[1:])
    }


def judgments(scores, device):
    indices = e.ids(device)
    questions = h.u.cases()
    refs = h.references("independent")
    lines = []
    for s in p.STUDIES:
        prior = None
        for k in e.order(s, device):
            dest = e.marker(s, k, device)
            if not dest.is_file():
                continue
            raw = e.checked(s, k, device)
            data = read(dest)["data"]
            a = s.PARENT if k == s.reset else k
            hits, votes, matches, mae = trial_metrics(
                raw, indices, questions, scores[a]
            )
            if k == s.PARENT:
                prior = hits
            if prior is None:
                raise ValueError("Missing matched baseline")
            misses = [
                len((refs[m][0] & set(indices)) - hits) if m in refs else "—"
                for m in h.fin.MODES
            ]
            lines.append(
                row(
                    k,
                    len(votes),
                    matches,
                    f"{mae:.4f}",
                    len(hits),
                    len(repeated_verdicts(raw)),
                    len(hits - prior),
                    len(prior - hits),
                    len(complete_groups(hits, indices)),
                    *misses,
                    f"{sum(data['buffers'].values()):,.2f}",
                    f"{data['seconds']:.1f}",
                )
            )
    if not lines:
        return []
    return [
        f"**{device.upper()} runs with {len(indices)} questions.** Each measurement uses one prompt at a time. First requires a correct first token. Agreement counts matching first choices between the forecast and execution. Error is the mean absolute difference in YES minus NO scores. Complete requires the right card and reading in addition to the verdict. Each group requires twelve complete replies. Teacher losses count successes by the 120B reference missed here, separately at 24 and 768 tokens. Times include model startup and generation. Buffers exclude other process memory. CPU uses four complete station pairs under a concurrent GPU workload, so its times depend on that load.",
        "",
        "Repeated counts replies beginning with YES or NO and producing either verdict token again in the continuation. Each reply counts at most once.",
        "",
        "| File | First | Agreement | Error | Complete | Repeated | Gained | Lost | Groups | Lost at 24 | Lost at 768 | MiB | Seconds |",
        "|---|" + "---:|" * 12,
        *lines,
        "",
    ]


def third():
    results = []
    refs = h.references("third")
    for s in p.STUDIES:
        prior = None
        for k in e.order(s, "gpu"):
            dst = e.third_file(s, k)
            if not dst.is_file():
                continue
            hits, groups = e.third_checked(s, k)
            data = read(dst)["data"]
            if k == s.PARENT:
                prior = hits
            if prior is None:
                raise ValueError("Missing baseline")
            results.append(
                row(
                    k,
                    len(hits),
                    len(hits - prior),
                    len(prior - hits),
                    len(groups),
                    *(sum(i % 60 // 20 == j for i in hits) for j in range(3)),
                    *(
                        len(refs[m][0] - hits) if m in refs else "—"
                        for m in h.fin.MODES
                    ),
                    f"{sum(data['buffers'].values()):,.2f}",
                    f"{data['seconds']:.1f}",
                )
            )
    if not results:
        return []
    return [
        "Third uses batched replies to the changed template and the new temperature questions. Compare each file with its own batched parent. A group needs twenty correct decisions with their citations.",
        "",
        "| File | Complete /1,440 | Gained | Lost | Groups /72 | Wave | Quake | Temperature | Lost at 24 | Lost at 768 | MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
    ]


def report():
    if not p.FORECAST.is_file():
        return []
    fit = p.records()
    predicted = p.forecasts()
    scores = predicted["scores"]
    return [
        "### Can the final projection take over the earlier readout?",
        "",
        "At each width the first twelve original station pairs provide 216 training questions that the deliberating teacher solved. Soft targets are predictions of the wider model’s layer 14 readout, fitted with each record excluded in turn. Contrast centers the desired score changes separately within each subject and station pair and then adds the pooled average. Hard uses the verified binary answers. Shuffle permutes soft targets within each group. Drop removes the fourth adapter direction without a repair. Extra adds the contrast correction without dropping a direction.",
        "",
        "Only the last feed-forward down projection changes. The first five edits per width keep the existing rank four. The extra version uses rank eight. All files were reloaded and checked before forecasting. No special output rule is used in generation.",
        "",
        "**Forecasts for the 864 first decisions.** These are estimates from saved unedited activations, the reloaded factors and an approximate reconstruction of the last layer. They omit free generation and competition from other words. Calibration scores use training questions and cannot measure generalization. Each of the 72 groups needs all twelve decisions.",
        "",
        "| File | Parameters | Bytes | Calibration /216 | Predicted /864 | Gained | Lost | Groups | Wave | Quake | Wind |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *forecast_rows(fit, scores),
        "",
        "Reconstruction checks compare with recorded original states on the same 864 prompts. Relative error uses the norm of the original final feed-forward contribution. Score error compares the reconstructed original YES minus NO score with the one observed on the GPU.",
        "",
        "| Width | Relative error | Mean absolute score error | Worst | Original choices changed |",
        "|---|---:|---:|---:|---:|",
        *(
            row(
                k,
                f"{z['relative']:.5f}",
                f"{z['mae']:.5f}",
                f"{z['worst']:.5f}",
                z["disagree"],
            )
            for k, z in predicted["checks"].items()
        ),
        "",
        *judgments(scores, "cpu"),
        *judgments(scores, "gpu"),
        *third(),
    ]
