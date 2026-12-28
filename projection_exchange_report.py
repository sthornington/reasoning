"""Separate a successful intervention from a useful physical file."""

from statistics import correlation

import month_progress as mp
import preserve_report as pr
import projection_exchange as x
import projection_gain as plain
import refit_report as refit
from followups import row
from width_study import read


def matched_scores(first, second):
    picked, controls = x.select(first)
    output = []
    for a, b in zip(picked, controls, strict=True):
        for i, label in ((a, "Selected"), (b, "Quiet")):
            own, other = second["layers"][str(i)]
            gain = x.error(second, second["cut"]) - x.error(second, own)
            contrast = (x.error(second, other) - x.error(second, own)) / 2
            output.append(
                [i, label, x.score(first, i), gain, contrast, min(gain, contrast)]
            )
    return output


def reduction(panel, baseline, after):
    energy = panel["energy"]
    return x.t.contrast((baseline, energy), (after, energy))


def by_domain(panel, chosen, neighbors):
    """Keep the pair order fixed when recalculating norms after dropping a skill."""
    import exchange_answers as a

    domains = [q.domain for q in a.cases()[::2]]
    if len(domains) != len(panel["cut"]) or len(domains) != 32:
        raise ValueError("Mismatched replication panel")
    for domain in a.s.s.lessons.KINDS:
        here = [i for i, d in enumerate(domains) if d == domain]
        rest = [i for i, d in enumerate(domains) if d != domain]
        if len(here) != 8:
            raise ValueError("Missing skill")

        def gap(indices, control):
            sub = {"energy": [panel["energy"][i] for i in indices]}
            return x.error(sub, [control[i] for i in indices]) - x.error(
                sub, [chosen[i] for i in indices]
            )

        yield [
            domain,
            sum(chosen[i] < panel["cut"][i] for i in here),
            gap(here, panel["cut"]),
            gap(here, neighbors),
            gap(rest, panel["cut"]),
            gap(rest, neighbors),
        ]


def candidates(n):
    return [*x.keys(n), plain.key(n)]


def rank_summary(panel):
    own = []
    swapped = []
    scores = []
    for i in range(26):
        a, b = [x.error(panel, v) for v in panel["layers"][str(i)]]
        own.append(x.error(panel, panel["cut"]) - a)
        swapped.append((b - a) / 2)
        scores.append(x.score(panel, i))
    return own, swapped, scores


def across(scans):
    if set(scans) != {14, 24}:
        return []
    rows = []
    for label, a, b in zip(
        ("Gain", "Exchange", "Score"),
        rank_summary(scans[24]),
        rank_summary(scans[14]),
        strict=True,
    ):
        count = sum(x > 0 and y > 0 for x, y in zip(a, b, strict=True))
        rows.append(
            row(
                label,
                sum(v > 0 for v in a),
                sum(v > 0 for v in b),
                count,
                f"{correlation(a, b, method='ranked'):+.4f}",
            )
        )
    return [
        "The exploratory comparison below uses all 26 discovery layers at matching indices. Positive counts refer to individual layer scores. Spearman correlation compares both complete rankings. This comparison reuses the same questions in related cuts. The layers are dependent and the scores do not measure answer quality.",
        "",
        "| Measure | Positive at 2.69B | Positive at 2.08B | Positive at both | Spearman |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    individual, deploy, tests, behavior, costs = [], [], [], [], []
    skills = []
    scans = {}
    files = ["teacher"]
    for n in x.t.WIDTHS:
        if not x.marker(n).exists():
            continue
        variants = x.keys(n)
        cfg = x.checked(variants[0])
        results = read(x.marker(n))["results"]
        first, second = results["discover"], results["repeat"]
        scans[n] = first
        metrics = results["files"]
        if plain.marker(n).exists():
            variants.append(plain.key(n))
            metrics[plain.key(n)] = plain.checked(n)
        base, fit, _ = x.sources(n)
        for domain, wins, *deltas in by_domain(
            second, metrics[variants[0]]["losses"], metrics[variants[1]]["losses"]
        ):
            skills.append(
                row(x.t.WIDTHS[n], domain, wins, *(f"{d:+.5f}" for d in deltas))
            )
        for i, label, *values in matched_scores(first, second):
            individual.append(
                row(x.t.WIDTHS[n], i, label, *(f"{v:+.5f}" for v in values))
            )
        for key in (base, fit, *variants):
            item = metrics[key]
            where = (
                ", ".join(map(str, item["layers"]))
                if "layers" in item
                else ("All" if key == fit else "None")
            )
            deploy.append(
                row(
                    x.t.FILES[key],
                    where,
                    f"{cfg['parameters']:,}",
                    f"{cfg['bytes']:,}",
                    f"{x.error(second, item['losses']):.5f}",
                )
            )
            if key != variants[0]:
                wins, delta, low, high = reduction(
                    second, item["losses"], metrics[variants[0]]["losses"]
                )
                tests.append(
                    row(
                        x.t.FILES[key],
                        wins,
                        f"{delta:+.5f}",
                        f"{low:+.5f} to {high:+.5f}",
                    )
                )
        arms = [base, *variants]
        files.extend(arms)
        part, amount = mp.comparisons(base, arms)
        behavior += part
        costs += amount
    if not individual:
        return []
    out = [
        "### Can paired activation exchanges choose which refitted layers to keep?",
        "",
        "The [selection rule](ACTIVATIONS.md#can-paired-activation-exchanges-choose-which-refitted-layers-to-keep) uses 16 new pairs for discovery, then tests the selected and quiet layers on 32 other pairs. For every question we compare its response to the changed premise with the response of the intact 3.22B student. The internal error E uses the final normalized hidden state at the last prompt token. It divides the norm of the difference from that target by the norm of the target. The model sees no supplied calculation or answer prefix.",
        "",
        "Each row changes one layer. Gain is the reduction in E from adding the refitted projection's correction. Exchange is half the increase in E when each question receives its partner's correction instead. The smaller of those two quantities is the score. Discovery and Repeat give the scores on separate panels. A positive score requires that the repair helps and that exchanging the correction makes the result worse.",
        "",
        "| Width | Layer | Choice | Discovery | Repeat gain | Repeat exchange | Repeat score |",
        "|---|---:|---|---:|---:|---:|---:|",
        *individual,
        "",
        *across(scans),
        "We copied whole packed down projections into the cut, verified every other byte and reloaded the files. The repack control repeats quantization on the selected layers without fitting. The complete refit replaces all 26 projections. Lower E is better.",
        "",
        "The [error-only control](ACTIVATIONS.md#does-the-exchange-itself-improve-layer-selection) uses the same discovery data to choose four refits by improvement alone, ignoring the exchanged activations. We added it after seeing the first 2.69B intervention results. Rows appear when the physical files pass validation.",
        "",
        "| File | Layers changed | Parameters | Bytes | Repeat E |",
        "|---|---|---:|---:|---:|",
        *deploy,
        "",
        "The next table subtracts the selected file's E from the listed file's E. Positive values favor selection. The descriptive intervals use 2,000 matched resamples within task and difficulty. Pairs counts individual reductions in squared error.",
        "",
        "| Comparator | Pairs /32 | Reduction | 95% interval |",
        "|---|---:|---:|---:|",
        *tests,
        "",
        "This exploratory check recomputes the error reduction within each skill and after removing that skill entirely. Positive values favor the chosen four. The first count compares the chosen four with the original cut. These results concern the internal response before generation.",
        "",
        "| Width | Skill | Improved /8 | Versus cut | Versus quiet | Other skills versus cut | Other skills versus quiet |",
        "|---|---|---:|---:|---:|---:|---:|",
        *skills,
        "",
    ]
    if behavior:
        out += [
            *refit.retention(candidates),
            "Autonomous deployments use neither paired activations nor a second model. The reference for successful decisions is the 120B teacher. Done requires the correct answer and the shortest permitted sequence of calls on 120 independent searches. Reading supplies the evidence in full.",
            "",
            "| Tokens | File | Web | Database | Answer | Invalid | Cutoff | Right | Done | Pairs /60 | Reading /24 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *pr.actions(files),
            "",
            "Gains and losses refer to the same teacher successes before and after each edit. All lost also counts regressions on tasks the teacher missed. The baseline is the local cut at the corresponding width.",
            "",
            "| Panel | File | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *behavior,
            "",
            "| Panel | File | Runtime buffers MiB | Total batch seconds |",
            "|---|---|---:|---:|",
            *costs,
            "",
        ]
    return out
