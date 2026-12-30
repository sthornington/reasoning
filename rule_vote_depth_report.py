"""Aggregate measured additions, reciprocal exchanges and exported attention edits."""

from statistics import fmean

import rule_vote_rank as rank
import rule_vote_report as votes
import rule_vote_swap as swap
from followups import row

d, f, gpu = swap.d, swap.f, swap.gpu


def label(site):
    if site in swap.SPANS:
        return "Layers " + swap.SPANS[site]
    return d.METHODS[site % 2].capitalize() + " " + str(site // 2)


def decompose(data, signals):
    rows = []
    for name, panel in (("Discovery", signals[:12]), ("Check", signals[12:])):
        sample = d.means(panel)
        for site in swap.sites(data["selection"]):
            if site in swap.SPANS:
                end = site - 52
                indices = range(end - 3, end + 1)
            else:
                indices = (site,)
            vals = [sum(sample[i][c] for i in indices) for c in range(3)]
            positive = sum(sum(x[i][2] for i in indices) > 0 for x in panel)
            rows.append(row(name, label(site), *(f"{z:+.3f}" for z in vals), positive))
        rows.append(
            row(
                name,
                "Total including runtime rounding",
                *(f"{sum(x):+.3f}" for x in zip(*sample, strict=True)),
                sum(sum(u[2] for u in x) > 0 for x in panel),
            )
        )
    return [
        "### Which layers favor the wrong answer at equality?",
        "",
        f"We captured the last position after attention and after the feed-forward step in all 26 layers. All 432 normalized vectors and scores exactly matched the original GPU run. We measured the contribution of each residual addition to the final YES minus NO score, using the original normalization denominator. The first attention step includes the embedding. The largest absolute difference between the summed contributions and the runtime score was {max(abs(x[-1]) for x in data['values']):.4f}.",
        "",
        "The earthquake and wave columns compare “below” with “less than” at equality. Positive values favor YES for “below”. To calculate excess, subtract the average difference at the neighboring measurements, then subtract the wave result from the earthquake result. Positive counts records with positive excess out of twelve. The discovery half determined the single sites. The last twelve were already in the original aggregate. The two-layer comparisons are exploratory and overlap the single sites. This table measures contributions to the score. An intervention can also change downstream computations.",
        "",
        "| Split | Addition | Earthquake | Wave | Excess | Positive |",
        "|---|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def exchanges(data, results, base):
    old = votes.cross_sets(base)
    rows = []
    for site in swap.sites(data["selection"]):
        changes = results["scores"][str(site)]
        full = [changes.get(str(i), u) for i, u in enumerate(base)]
        new = votes.cross_sets(full)
        for key, (before, _) in old.items():
            subject, word = key
            eq = (9 if subject == "Quake" else 0) + (4 if word == "Below" else 5)
            delta = [
                f.margin(full[i]) - f.margin(base[i]) for i in range(eq, len(base), 18)
            ]
            after = new[key][0]
            rows.append(
                row(
                    label(site),
                    subject,
                    word,
                    f"{fmean(delta[:12]):+.3f}",
                    f"{fmean(delta[12:]):+.3f}",
                    sum(
                        f.winner(full[i]) == swap.v.NO for i in range(eq, len(base), 18)
                    ),
                    len(before["six"]),
                    *votes.changed(after["six"], before["six"]),
                )
            )
    return [
        "### Can an activation swap repair the decision?",
        "",
        f"Exchange only the last-position addition with the one from the synonymous question, then run the remaining layers. Each recipient keeps its own prefix. In the two-layer tests we exchange the net addition at the end of both layers. All {results['replays']} original, identity and rollback probes reproduced the unmodified result exactly.",
        "",
        "First and last give the mean change in the YES minus NO score at equality in each half. A negative change favors the correct NO. Right at equality counts correct first tokens out of 24. The final four columns require all six first tokens for a record, including the three unchanged “at least” decisions. Below and Less than identify the recipient. Every swap uses a second prompt and does not itself change a weight.",
        "",
        "| Addition | Subject | Recipient | First | Last | Right at equality | Prior six | Now six | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def fitting():
    fit = rank.records()
    gate = fit["screen"]
    n = len(gate["indices"])
    lines = [
        "### Can a single rank reproduce the change?",
        "",
        f"On {n} of the first twelve earthquake records, the deliberating teacher answered both equivalent questions correctly and the student failed only on “below” at equality. The layer 23 attention swap reduced the student’s YES margin on {gate['lowered']} of those records.",
        "",
    ]
    if not gate["passed"]:
        return lines + [
            "The intervention failed the selection rule. No adapter was fitted.",
            "",
        ]
    rows = []
    for arm in rank.ARMS:
        x = fit["files"][arm]
        rows.append(
            row(
                arm,
                x["layer"],
                x["strength"],
                f"{x['norm']:.4g}",
                f"{x['target']:.3f}",
                f"{x['other_rms']:.3f}",
                f"{x['parameters']:,}",
                f"{x['bytes']:,}",
            )
        )
    return lines + [
        f"The average decrease was {gate['means'][0]:.3f} at layer 23 and {gate['means'][1]:.3f} at layer 7. The teacher selects examples. The direction comes from the student. The fit uses only the first twelve records and 24 control openings. The projection also sees the penultimate position with target zero. All four files preserve the original packed base and every existing adapter tensor.",
        "",
        "Norm is the Frobenius norm of the additional weight matrix. Fitted and Other show the mean prediction on the targets and root mean square on the zero controls before scaling the output. Parameters and bytes include both files. See the complete answer table above for generated responses. The second half is an internal check. Unseen decisions are needed to establish transfer.",
        "",
        "| Adapter | Layer | Scale | Norm | Fitted | Other | Parameters | Bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not d.DONE.is_file():
        return []
    data, signals = d.checked()
    lines = decompose(data, signals)
    if swap.DONE.is_file():
        lines += exchanges(data, swap.checked(), gpu.checked("parent")["cross"])
    if rank.DONE.is_file():
        lines += fitting()
    lines += compact()
    lines += tool_changes()
    return lines


def compact():
    import rule_vote_finish as fin

    study = fin.span
    if not study.DONE.is_file():
        return []
    fit = study.records()
    stats = fit["calibration"]
    files = []
    outcomes = []
    (old, _), raw = fin.checked("parent", "direct")
    baseline = old["Replies"]
    earlier = set(range(216))
    training = set(rank.records()["screen"]["indices"])
    eq = set(range(13, 432, 18))
    for arm in (*study.ARMS, study.reset):
        if arm != study.reset:
            x = fit["files"][arm]
            files.append(
                row(
                    arm,
                    f"{x['parameters']:,}",
                    f"{x['bytes']:,}",
                    f"{x['activation_error']:.7f}",
                    f"{x['weight_error']:.7f}",
                )
            )
        if not fin.marker(arm, "direct").exists():
            continue
        (sets, _), measured = fin.checked(arm, "direct")
        right = sets["Replies"]
        same = sum(
            u == w for u, w in zip(measured["replies"], raw["replies"], strict=True)
        )
        outcomes.append(
            row(
                arm,
                len(right),
                len(right - baseline),
                len(baseline - right),
                len(right & training),
                len((right & eq & earlier) - training),
                len((right & eq) - earlier),
                len((right - baseline) - earlier),
                len((baseline - right) - earlier),
                len(sets["Quake Nine"]),
                len(sets["Wave Nine"]),
                same,
                f"{measured['seconds']:.2f}",
                f"{sum(measured['buffers'].values()):.2f}",
            )
        )
    lines = [
        "### Can a two-layer change fit at the original size?",
        "",
        "Fit a single coefficient at the input to layer 23’s feed-forward output projection. Write the average difference in the net residual addition across layers 22 and 23 at that endpoint. We use the same eight teacher-screened examples and 24 tool openings. The correction applies throughout the prompt and reply. No second request is available at inference.",
        "",
        f"The median calibrated gain was {fit['gain']:.3f}. The coefficient averaged {stats['unscaled']:.3f} on the eight training targets before rescaling to one. After rescaling, root mean squared responses were {stats['other']:.3f} on other final positions and {stats['prefix']:.3f} on earlier positions with equal total weight per prompt. Every final vector and score matched the original during input capture.",
        "",
        "Zero, Add and Reverse have eight stored slots at this projection, including three padded slots. Zero reproduces the original update, Add includes the correction, and Reverse changes its sign. Active and Weight both keep the original four slots. Active retains the four output directions carrying the most energy on calibration prompts. Weight retains the four leading directions of the weight matrix. Errors are squared residuals relative to the unrounded five-component map, normalized by its squared energy in activation or weight space. Lower error need not predict better decisions.",
        "",
        "| File | Parameters | Bytes | Activation error | Weight error |",
        "|---|---:|---:|---:|---:|",
        *files,
        "",
    ]
    if outcomes:
        lines += [
            "Count complete decisions with citations out of 432. Changes use the original short student. The three equality columns cover eight training targets, four other first-half records and twelve in the internal check. Check gains and losses include all 216 second-half answers. Nine requires every response for that subject to be correct on a record. Identical counts exact replies including length and stop status. Seconds cover one batched pass. Buffers are server allocations, excluding other process memory.",
            "",
            "| File | Right | Gained | Lost | Trained /8 | Other /4 | Check /12 | Check gained | Check lost | Quake nine /24 | Wave nine /24 | Identical | Seconds | MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *outcomes,
            "",
        ]
    return lines


def tool_changes():
    import rule_anchor_errors as errors
    from width_study import read

    trial = errors.trial
    study = trial.span
    rows = []
    for panel in trial.live.PANELS:
        finished = [a for a in study.ARMS if trial.marker(a, panel).is_file()]
        if not finished:
            continue
        questions = errors.panels(panel)
        gold = {
            (label, q["uid"]): errors.e.target(q, cat)
            for label, (items, book, cat) in zip(
                ("first", "second"), questions, strict=True
            )
            for q in items
        }
        needs, base = errors.status(
            read(trial.marker(study.PARENT, panel))["data"], questions
        )
        if set(gold) != set(base) or set(gold.values()) != {"YES", "NO"}:
            raise ValueError("Misaligned targets")
        for arm in finished:
            current, now = errors.status(
                read(trial.marker(arm, panel))["data"], questions
            )
            if current != needs:
                raise ValueError("Different search requirements")
            for sign in ("YES", "NO"):
                keys = {j for j, z in gold.items() if z == sign and needs[j] != "read"}
                old = {j for j in keys if base[j] == "solved"}
                edited = {j for j in keys if now[j] == "solved"}
                lost = old - edited
                early = sum(
                    now[j] in {"redundant", "first", "later", "extra"} for j in lost
                )
                wrong = sum(now[j] == "judgment" for j in lost)
                rows.append(
                    row(
                        panel,
                        arm,
                        sign,
                        len(keys),
                        len(old),
                        len(edited),
                        len(edited - old),
                        len(lost),
                        early,
                        wrong,
                        len(lost) - early - wrong,
                    )
                )
    if not rows:
        return []
    return [
        "### Did the edit favor one answer on autonomous searches?",
        "",
        "Group each search by its required verdict and compare the edited student to the original. Year counts both wordings separately. Exclude tasks with all evidence supplied. A lost search is assigned to its earliest failure. Tool covers wrong, redundant or extra lookups. Judgment requires the necessary lookups followed by the wrong decision. Other includes unfinished replies and citation errors.",
        "",
        "| Panel | Edit | Required | Cases | Prior | Now | Gained | Lost | Tool | Judgment | Other |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
