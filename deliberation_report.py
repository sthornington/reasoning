"""Compare answer schedules using the same cached work and teacher questions."""

import rule_deliberation as d
from followups import row
from timed_report import change


def compare(panel, data, teacher):
    modes = data["modes"]
    base = d.t.e.pairs(modes["00"]["scores"])
    values, boundaries, runtime = [], [], []
    work = data["work"]
    for k, name in d.t.MODES.items():
        out = modes[k]
        scores = out["scores"]
        hits = d.t.e.pairs(scores)
        values.append(
            row(
                panel,
                name,
                scores.count("correct"),
                scores.count("extra"),
                scores.count("timeout"),
                len(hits),
                *change(base, hits),
                len(teacher & hits),
                len(teacher - hits),
                len(teacher & (hits - base)),
                len(teacher & (base - hits)),
            )
        )
        runtime.append(
            row(
                panel,
                name,
                sum(v[2] for v in work) + sum(out["lengths"]),
                f"{data['seconds']:.2f}",
                f"{out['seconds']:.2f}",
                f"{out['switch'] * 1000:.2f}",
                f"{sum(data['buffers'].values()):,.2f}",
                data["state"],
            )
        )
    for status, label in zip(d.STATES, ("Natural", "Early stop", "Limit"), strict=True):
        indices = [i for i, v in enumerate(work) if v[0] == status]
        boundaries.append(
            row(
                panel,
                label,
                len(indices),
                *(
                    sum(modes[k]["scores"][i] == "correct" for i in indices)
                    for k in d.t.MODES
                ),
            )
        )
    return values, boundaries, runtime


def report():
    from signed_transfer import answers

    results, boundaries, runtime = [], [], []
    for panel, bench in d.t.PANELS.items():
        if d.marker(panel).exists():
            teacher = answers(
                bench.questions(), bench.checked("teacher", d.LIMIT)[0]["rows"]
            )
            v, b, r = compare(panel, d.checked(panel), teacher)
            results.extend(v)
            boundaries.extend(b)
            runtime.extend(r)
    if not results:
        return []
    return [
        "### Does the timing gain survive a longer calculation?",
        "",
        "The [768-token experiment](ACTIVATIONS.md#does-first-token-amplification-survive-deliberation) gives the 2.69B student the same work for all four ways of writing its answer. We reuse each question from the short test. The model does its own work with the original signed weights. Double changes 24 rows for the entire answer. First only changes them for the first choice after the boundary. Later only changes them from the second choice onward. The original tokens must repeat exactly after restoring the weights.",
        "",
        "Each panel has 144 questions in 72 pairs. Right requires an exact reply. Extra counts completed answers with the expected beginning and additional text. Gains and losses compare with Original. The interval resamples the twelve name groups. The last four counts cover only pairs solved by the 120B teacher with its own 768-token allowance.",
        "",
        "| Panel | Answer timing | Right | Extra | Timeout | Pairs | Gained | Lost | Net 95% interval | Teacher kept | Missed | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
        *results,
        "",
        "Natural means the student chose to end its work. It can spend the remaining tokens on its reply. A premature stop or the 741-token work limit triggers the same fixed boundary and 24-token answer allowance as the portable runner. These counts are individual correct replies. A gain after a forced stop alone would have limited relevance to natural replies.",
        "",
        "| Panel | Boundary | Prompts | Original | Double | First only | Later only |",
        "|---|---|---:|---:|---:|---:|---:|",
        *boundaries,
        "",
        "The single file has 2,692,905,984 parameters and occupies 1,572,387,744 bytes. Each schedule includes the same work charge, including sampled stops and any forced boundary. Work seconds include prompt processing and are repeated in each row for comparison. Answer seconds include switching and cache restoration. These are one run in fixed order with up to 24 concurrent prompts. CUDA buffers exclude the host copy of the changed rows.",
        "",
        "| Panel | Answer timing | Tokens | Work s | Answer s | Switch ms | CUDA MiB | Row state bytes |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *runtime,
        "",
    ]
