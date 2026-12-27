"""Aggregate exact preservation after compressing the trained model."""

from statistics import mean

import live_reserve as live
import route_revision as revision
import trained_deploy as deployed
import trained_order as t
from followups import row
from logic_report import live_scores
from prefix_report import direct
from selective_report import revision_scores
from width_study import read


def overlap(source, current):
    return [len(source & current), len(source - current), len(current - source)]


def revised():
    results = []
    for mode, budget in revision.r.MODES.items():
        if not revision.marker(t.PARENT, mode).is_file():
            continue
        _, base = revision_scores(revision.checked(t.PARENT, mode))
        teacher = None
        if revision.marker("teacher", mode).is_file():
            _, teacher = revision_scores(revision.checked("teacher", mode))
        for key, title in [
            (t.PARENT, "Trained Q4"),
            *((k, t.ARMS[a]) for k, a in t.KEYS.items()),
        ]:
            if not revision.marker(key, mode).is_file():
                continue
            scores, current = revision_scores(revision.checked(key, mode))
            results.append(
                row(
                    budget,
                    title,
                    *scores,
                    *overlap(base, current),
                    "–" if teacher is None else len(teacher - current),
                )
            )
    if len(results) < 2:
        return []
    return [
        "Repeat the [four-decision test](#does-the-student-react-only-to-relevant-changes) on the identical 16 maps. Kept, Lost and New count complete sets of four relative to the trained Q4 file. Missed counts teacher sets missing at that budget once verified. The original training run was chosen after the first evaluation, so these are paired retention checks on reused questions.",
        "",
        "| Tokens | Order | Right /192 | Cut | Stable /48 | Changed /48 | Both /48 | Maps /16 | Kept | Lost | New | Missed |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
    ]


def guard():
    trace = t.d.trace
    tools = []
    reasoning = []
    for key, arm in t.KEYS.items():
        if trace.tool.done(key).is_file():
            cfg = deployed.config(key)
            old = direct(t.d.config(*t.d.ROLES[t.PARENT]), t.PARENT, t.SOURCE)
            now = direct(cfg, key, t.SOURCE, key)
            info = read(trace.tool.done(key))
            for skill, prior in old.items():
                tools.append(
                    row(
                        t.ARMS[arm],
                        skill,
                        len(prior),
                        len(now[skill]),
                        *overlap(prior, now[skill]),
                        f"{sum(info['buffers'].values()):,.0f}",
                        f"{info['seconds']:.2f}"
                        if info["seconds"] is not None
                        else "–",
                    )
                )
        if live.path(key, "reserve").is_file():
            before, _ = live_scores(t.PARENT, "reserve")
            teacher, _ = live_scores("teacher", "ordinary")
            current, _ = live_scores(key, "reserve")
            for skill, prior in before.items():
                reasoning.append(
                    row(
                        t.ARMS[arm],
                        skill,
                        len(prior),
                        len(current[skill]),
                        *overlap(prior, current[skill]),
                        len(teacher[skill] - current[skill]),
                    )
                )
    out = []
    if tools:
        out.extend(
            [
                "These independent 24-token responses compare each file to the trained Q4 parent. Read supplies evidence. Search requires tool calls. MiB sums GPU buffers. Seconds covers the 288 route calls for that entire file, repeated for reference on each row. A resumed run has no full timing.",
                "",
                "| Order | Task | Parent | After | Kept | Lost | New | MiB | Seconds |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *tools,
                "",
            ]
        )
    if reasoning:
        out.extend(
            [
                "The separate live reasoning panel gives 768 tokens per answer. Missed counts teacher successes missing after compression.",
                "",
                "| Order | Skill | Parent | After | Kept | Lost | New | Missed |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
                *reasoning,
                "",
            ]
        )
    return out


def report():
    if not t.DONE.is_file():
        return []
    results = []
    ref = t.checked("plain")
    source = t.d.config(*t.d.ROLES[t.PARENT])["weights"]
    for arm, title in t.ARMS.items():
        info = t.checked(arm)
        logs = info["layers"]
        ratios = [
            a["error"] / b["error"] for a, b in zip(logs, ref["layers"], strict=True)
        ]
        results.append(
            row(
                title,
                f"{mean(ratios):.2%}",
                sum(r < 1 for r in ratios),
                sum(r > 1 for r in ratios),
            )
        )
    return [
        "## Does sorting preserve a rule learned before compression?",
        "",
        f"Keep the trained attention weights fixed. [Reorder linked feed-forward channels](ACTIVATIONS.md#can-we-organize-a-model-after-it-learns-the-rule) and compress the output projections to Q3_K. File size falls from {source['bytes']:,} to {ref['bytes']:,} bytes ({1 - ref['bytes'] / source['bytes']:.2%} smaller). Padding increases the parameter count from {source['parameters']:,} to {ref['parameters']:,}. Every other tensor outside the three feed-forward projections per layer matches the trained file byte for byte.",
        "",
        "Error is the mean of 26 ratios to the original order. Weight the squared column errors by earlier activation energy. This estimate excludes interactions between channels. The whole-block control retains every decoded value after undoing the permutation.",
        "",
        "| Channel order | Relative error | Lower /26 | Higher /26 |",
        "|---|---:|---:|---:|",
        *results,
        "",
        *revised(),
        *moving_results(),
        *moving_results("deliberating"),
        *location_report(),
        *effort(),
        *guard(),
    ]


def paired_sets(a, b, n):
    from condition_report import interval

    if n <= 0 or (a | b) - set(range(n * 3)):
        raise ValueError("Unknown start")
    changes = [
        100 * sum(int(k in b) - int(k in a) for k in range(i, i + 3)) / 3
        for i in range(0, n * 3, 3)
    ]
    return [
        *overlap(a, b),
        sum(x > 0 for x in changes),
        sum(x < 0 for x in changes),
        f"{mean(changes):+.2f}",
        interval(changes),
    ]


def moving_results(mode="direct"):
    import moving_revision as m

    table = []
    outcomes = {}
    names = {
        "teacher": "120B",
        "parent-core": "Original 3.22B",
        "selective-narrow-full": "Trained 2.45B",
        t.PARENT: "Trained 3.22B",
        **{k: t.ARMS[a] for k, a in t.KEYS.items()},
    }
    for k, label in names.items():
        if not m.marker(k, mode).is_file():
            continue
        scores, ok = revision_scores(m.checked(k, mode), m.cases())
        outcomes[k] = ok
        table.append(
            row(
                label,
                *scores,
                len(outcomes["teacher"] - ok)
                if k != "teacher" and "teacher" in outcomes
                else "–",
            )
        )
    if not table:
        return []
    out = [
        "### What if the revised instruction moves?"
        if mode == "direct"
        else "### Does deliberation help on moving corrections?",
        "",
        f"Use the 24 maps with the edited table at positions two through six. Ask each question independently with a {m.v.r.MODES[mode]}-token deadline. Stable and Changed each require two correct answers. Both requires all four. Maps requires all twelve. Missed counts the teacher’s complete sets of four missing from a student at this deadline.",
        "",
        "| File | Right /288 | Cut | Stable /72 | Changed /72 | Both /72 | Maps /24 | Missed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]
    if set(m.KEYS) <= outcomes.keys():
        reference = outcomes[t.PARENT]
        common = reference - set.union(*(outcomes[k] for k in t.KEYS))
        out.extend(
            [
                "Each row below covers four maps. Shared losses count trained successes absent from all three compressed versions. Locations and requested depths vary together, so a separate [matched test](ACTIVATIONS.md#holding-the-answer-fixed-as-the-edit-moves) fixes both requested depths and changes only which table is edited.",
                "",
                "| Early stop | Edit | Late stop | Trained /12 | Original order | Whole blocks | Activation energy | Shared losses |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for i, limits in enumerate(m.LIMITS):
            subset = {j for j in range(72) if j // 3 % len(m.LIMITS) == i}
            out.append(
                row(
                    *limits,
                    *(
                        len(subset & x)
                        for x in (reference, *(outcomes[k] for k in t.KEYS), common)
                    ),
                )
            )
        out.append("")
    comparisons = []
    for key in t.KEYS:
        for prior in (t.PARENT, "distilled-plain", "distilled-blocks"):
            if key == prior:
                break
            if {key, prior} <= outcomes.keys():
                comparisons.append(
                    row(
                        names[prior],
                        names[key],
                        *paired_sets(outcomes[prior], outcomes[key], 24),
                    )
                )
    if comparisons:
        out.extend(
            [
                "Compare complete sets of four. Up and Down count maps where more or fewer starts pass. Exploratory intervals resample the 24 maps, keeping all three starts together.",
                "",
                "| From | To | Kept | Lost | New | Up | Down | Net pp | 95% interval |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *comparisons,
                "",
            ]
        )
    return out


def location_report():
    import matched_positions as matched

    results, detail = [], []
    names = {
        "teacher": "120B",
        t.PARENT: "Trained 3.22B",
        **{k: t.ARMS[a] for k, a in t.KEYS.items()},
    }
    both = {}
    for key, name in names.items():
        if not matched.marker(key).is_file():
            continue
        right, five, six = matched.score(matched.checked(key))
        both[key] = five & six
        results.append(
            row(
                name,
                right,
                len(five),
                len(six),
                len(five - six),
                len(six - five),
                len(both[key]),
                len(both["teacher"] - both[key])
                if key != "teacher" and "teacher" in both
                else "–",
            )
        )
        if key in t.KEYS and t.PARENT in both:
            source = both[t.PARENT]
            detail.append(
                row(
                    name,
                    *overlap(source, both[key]),
                    len(source - five),
                    len(source - six),
                )
            )
    if not results:
        return []
    output = [
        "### Does the location of the correction matter?",
        "",
        "On 32 new maps, two different corrections give identical final destinations. Ask about steps two and six with no edit and with changes at step five or six. Each position requires all four answers for one start. Both requires all six unique answers. Missed counts sets of six completed by the teacher and absent from the file under the same 24-token limit.",
        "",
        "| Model | Exact /576 | Fifth /96 | Sixth /96 | Fifth only | Sixth only | Both /96 | Missed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
    ]
    if detail:
        output.extend(
            [
                "Kept, Lost and New count sets of six against the trained Q4 model. For its successful starts, score the two edits separately. Losses can overlap.",
                "",
                "| Order | Kept | Lost | New | Failed fifth | Failed sixth |",
                "|---|---:|---:|---:|---:|---:|",
                *detail,
                "",
            ]
        )
    if set(matched.KEYS) <= both.keys():
        comparisons = []
        for before, after in (
            (t.PARENT, "distilled-energy"),
            ("distilled-plain", "distilled-energy"),
            ("distilled-blocks", "distilled-energy"),
        ):
            comparisons.append(
                row(
                    names[before],
                    names[after],
                    *paired_sets(both[before], both[after], matched.N),
                )
            )
        output.extend(
            [
                "The sorted file must handle both corrections for the same start. Intervals resample the 32 maps. Up and Down count maps that gained or lost complete starts.",
                "",
                "| From | To | Kept | Lost | New | Up | Down | Net pp | 95% interval |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *comparisons,
                "",
            ]
        )
    return output


def output_tokens(key, rows):
    # vLLM counts the terminal token. Portable.decode removes exactly one on EOS.
    return sum(r["tokens"] + int(key != "teacher" and r["done"]) for r in rows)


def effort():
    import moving_revision as moving

    labels = {
        "teacher": "Teacher",
        "parent-core": "Original 3.22B",
        "selective-narrow-full": "Trained 2.45B",
        t.PARENT: "Trained 3.22B",
        **{k: t.ARMS[a] for k, a in t.KEYS.items()},
    }
    table = []
    for panel, study, qs in [
        ("Fourth", revision, revision.fresh()),
        ("Moving", moving, moving.cases()),
    ]:
        if not study.marker("teacher", moving.MODE).is_file():
            continue
        teacher = revision_scores(study.checked("teacher", moving.MODE), qs)[1]
        for key, label in labels.items():
            for mode, budget in revision.r.MODES.items():
                if not study.marker(key, mode).is_file():
                    continue
                values = study.checked(key, mode)
                scores, sets = revision_scores(values, qs)
                total = output_tokens(key, values)
                table.append(
                    row(
                        panel,
                        label,
                        budget,
                        scores[1],
                        f"{total / len(values):.1f}",
                        f"{total / len(sets):.1f}" if sets else "–",
                        len(sets),
                        len(teacher & sets),
                        len(teacher - sets),
                        len(sets - teacher),
                    )
                )
    if not table:
        return []
    return [
        "### How much generation did the decision take?",
        "",
        "Here the reference is always the 120B teacher with 768 tokens available. A 24-token row compares a direct response with a deliberating teacher, so the budgets differ. The other tables compare equal budgets. Fourth has 48 sets of four and Moving has 72. Shared, Missed and Extra count matched complete sets against that longer teacher run.",
        "",
        "Tokens per reply includes the generated end token and all unsuccessful attempts. Tokens per set divides all generated tokens by the number of correct sets, with a dash for zero. This measures generation length. Model sizes, tokenizers, prompt processing and hardware also affect cost.",
        "",
        "| Panel | File | Limit | Cut | Tokens per reply | Tokens per set | Sets | Shared | Missed | Extra |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]
