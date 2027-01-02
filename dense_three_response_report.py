"""Publish aggregate causal tests, crossing failures, routing and paired teacher losses."""

import dense_three_action_exit_report as prior
import dense_three_response_serve as v
from dense_channel_report import table
from followups import row

g, r, z, n = v.g, v.r, v.z, v.n
q, p, a, m = g.q, g.p, g.a, g.m
TITLE = "**Can sorting by a repeatable response preserve a decision across wording changes?**"
ANCHOR = (
    "can-sorting-by-a-repeatable-response-preserve-a-decision-across-wording-changes"
)
GATE = "can-we-keep-tool-routing-fixed-while-changing-the-answer"


def milestones():
    yield z.DONE
    for group in r.COHORTS:
        for s in a.TEST:
            yield r.marker(group, s)
            for mode in p.ref.MODES:
                yield (
                    (a.fresh() if group == r.OLD else r.panel.cohort())
                    .reference(s)
                    .marker(mode)
                )
    for device in (v.CPU, v.GPU):
        yield v.marker(device, len(g.ORDER))


def changes(pairsets, count):
    for (d, arm), solved in pairsets.items():
        refs = []
        if arm != m.BASE:
            refs.append((d, m.BASE))
        if arm == g.GATE:
            refs.extend([(d, z.BOOST), (d, g.CONTROL)])
        if (
            (11, m.BASE) in pairsets
            and d != 11
            and arm in (m.BASE, z.BOOST, g.GATE, z.surgery.FIT)
        ):
            refs.append((11, m.BASE))
        for ref in refs:
            yield row(d, arm, *ref, *prior.difference(pairsets[ref], solved, count))


def teachers(group, count, outcomes):
    source = a.fresh() if group == r.OLD else r.panel.cohort()
    refs = {s: source.reference(s) for s in a.TEST}
    lines = []
    for mode in p.ref.MODES:
        if not all(obj.marker(mode).is_file() for obj in refs.values()):
            continue
        right, solved = prior.outcomes(
            {s: obj.checked(mode) for s, obj in refs.items()}, a.TEST, count
        )
        rows, skills = [], []
        kept = {}
        for (d, arm), (answers, both) in outcomes.items():
            kept[d, arm] = both & solved
            rows.append(
                row(
                    d,
                    arm,
                    len(right),
                    len(answers & right),
                    len(right - answers),
                    len(solved),
                    len(solved & both),
                    len(solved - both),
                    len(both - solved),
                )
            )
            for k in q.SKILLS:
                matches = {pair for pair in solved if pair[0] == k}
                skills.append(
                    row(
                        d,
                        arm,
                        k,
                        len(matches),
                        len(matches & both),
                        len(matches - both),
                    )
                )
        lines.extend(
            [
                f"Same-case comparison with the {mode} 120B teacher. Extras are successes outside the teacher set. Gain and loss comparisons below count only teacher successes.",
                "",
                *table(
                    "Depth/Fit/Teacher right/Kept/Lost/Teacher pairs/Kept/Lost/Extras",
                    rows,
                    2,
                ),
                *table(
                    "Depth/Fit/Base depth/Base/Kept/Gained/Lost/Net/Low/High",
                    list(changes(kept, count)),
                    4,
                ),
                *table("Depth/Fit/Skill/Teacher pairs/Kept/Lost", skills, 3),
            ]
        )
    return lines


def summarize(group, forms, count, results):
    totals, details, coverage = [], [], []
    outcomes = {}
    for key in results[forms[0]]:
        d, arm = key
        series = {s: results[s][key][0] for s in forms}
        answers, solved = prior.outcomes(series, forms, count)
        outcomes[key] = answers, solved
        singles = [len(prior.outcomes(series, [s], count)[1]) for s in forms]
        totals.append(
            row(
                d,
                arm,
                *singles,
                len(answers),
                len(solved),
                *(sum(k == skill for k, _ in solved) for skill in q.SKILLS),
            )
        )
        changed, outside = [sum(results[s][key][i] for s in forms) for i in (1, 2)]
        for k in q.INTERACTIVE:
            legal = {
                i
                for i in range(count)
                if all(series[s][0][k, i, j][0] for j in (0, 1) for s in forms)
            }
            done = sum(skill == k for skill, _ in solved)
            if done > len(legal):
                raise ValueError("Unattainable observation")
            coverage.append(row(d, arm, k, count - len(legal), len(legal) - done, done))
        details.append(row(d, arm, changed, outside))
    lines = [
        *table(
            "Depth/Fit/"
            + "/".join(forms)
            + "/Right/Pairs/Arithmetic/Order/Riddle/Grid/Reading/Lookup/Game",
            totals,
            2,
        ),
        *table(
            "Depth/Fit/Base depth/Base/Kept/Gained/Lost/Net/Low/High",
            list(changes({k: v[1] for k, v in outcomes.items()}, count)),
            4,
        ),
        *table("Depth/Fit/Changed actions/Changed groups", details, 2),
        *table(
            "Depth/Fit/Skill/Failed opening/Failed after opening/Completed", coverage, 3
        ),
    ]
    if tuple(forms) == tuple(a.TEST):
        lines += teachers(group, count, outcomes)
    return lines


def rivals(src, key, raw, missed):
    """Count competing actions only for pairs crossing but not winning outright."""
    groups = {}
    seen = set()
    for s, data in raw.items():
        values = dict(
            zip(src.requests(s), n.FLOATS.iter_unpack(r.block(data, key)), strict=True)
        )
        for case in src.panel(s):
            pair = case.skill, case.pair
            if pair not in missed:
                continue
            prompt = q.follow(case) if case.move else (case.system, case.user)
            chosen = g.act(values[prompt])[0]
            if chosen != case.target:
                groups.setdefault((case.skill, s, chosen), set()).add(pair)
                seen.add(pair)
    if seen != missed:
        raise ValueError("Unexplained loss after crossing")
    return [row(*key, *labels, len(pairs)) for labels, pairs in sorted(groups.items())]


def held(group):
    forms = [s for s in a.TEST if r.marker(group, s).is_file()]
    if not forms:
        return []
    data = {s: g.replay(group, s) for s in forms}
    diagnostics = []
    competitors = []
    swaps = []
    raw = {s: r.marker(group, s).with_suffix(".bin").read_bytes() for s in forms}
    for d in a.DEPTHS:
        for name in z.FRAMES:
            rows = [
                v[3:]
                for s in forms
                for v in r.checked(group, s)[1]
                if v[:2] == [d, name]
            ]
            swaps.append(row(d, name, *(sum(col) for col in zip(*rows, strict=True))))
        for arm in z.ARMS:
            key = d, arm
            levels = [
                prior.decompose(
                    r.source(group).panel(s), n.FLOATS.iter_unpack(r.block(raw[s], key))
                )
                for s in forms
            ]
            stages = [set.intersection(*v) for v in zip(*levels, strict=True)]
            series = {s: data[s][key][0] for s in forms}
            if stages[-1] != prior.outcomes(series, forms, q.N)[1]:
                raise ValueError("Decision stages disagree")
            diagnostics.append(row(d, arm, *map(len, stages)))
            if d == v.D:
                competitors.extend(
                    rivals(r.source(group), key, raw, stages[1] - stages[2])
                )
    desc = "Earlier diagnostic set" if group == r.OLD else "Independent families"
    return [
        f"**{desc}**. {len(forms)} of three phrasings verified. Each description uses the same 168 pairs. The swap table pools final turns, including unearned observations. The other comparisons require each success in every available phrasing. Score restoration was exact.",
        "",
        *table("Depth/Directions/Both correct/Both reversed/Both moved", swaps, 2),
        *table("Depth/Fit/Direction/Cross/Pick/Finish", diagnostics, 2),
        "Among pairs that crossed but failed against all nine choices, count the competing actions that won at nine blocks. A pair may have more than one competitor or failing wording.",
        "",
        *table("Depth/Fit/Skill/Form/Competing choice/Pairs", competitors, 5),
        *summarize(group, forms, q.N, data),
    ]


def physical(device):
    if not v.marker(device, len(g.ORDER)).is_file():
        return []
    records, combined = v.validate(device)
    rows = []
    total = len(v.stage().inputs(device))
    count = v.stage().sample(device)
    for arm, (info, results, seconds, rss, matched, error) in records.items():
        rows.append(
            row(
                arm,
                info["parameters"] + n.K * (n.D + 1),
                info["bytes"] + n.HEAD,
                f"{seconds:.3f}",
                f"{1000 * seconds / total:.1f}",
                f"{rss:.1f}",
                total,
                matched,
                f"{error:.3g}",
            )
        )
    body = records[m.BASE][0]
    table_bytes = n.K
    packed = body["bytes"] + 2 * n.HEAD + table_bytes
    params = body["parameters"] + 2 * n.K * (n.D + 1)
    data = {
        s: {(v.D, arm): value for arm, value in scores.items()}
        for s, scores in combined.items()
    }
    return [
        f"**Nine-block deployment on {device.upper()}**. {count} independent families per skill across all three phrasings. Timings include repeat checks. Peak process memory covers the host. Each physical run reopened one action layer. The pooled rollback had identical scores. Replaying two physical executions together checks routing decisions. A single shared body with both layers and the nine-byte table would require {packed:,} bytes and {params:,} model parameters. Single-pass routed latency and peak memory remain unmeasured.",
        "",
        *table(
            "Fit/Parameters/Bytes/Seconds/ms per request/RSS MiB/Inputs/Same as replay/Max error",
            rows,
            1,
        ),
        *summarize(r.NEW, a.TEST, count, data),
    ]


def report():
    if not z.DONE.is_file():
        return []
    files = z.checked()
    rows = []
    for d in a.DEPTHS:
        for arm in z.EDITS:
            _, kind, mult, size, lo, hi = files[z.head(d, arm).name]
            rows.append(
                row(
                    d,
                    arm,
                    kind,
                    f"{mult:+.3f}",
                    f"{size:.4f}",
                    f"{lo:.5f}",
                    f"{hi:.5f}",
                )
            )
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Rank directions by how much they respond to a changed premise averaged across two wordings relative to all variation on 993 earlier teacher actions. Gain adds three times the leading 16 components. Drop removes them and reverse flips their sign. Weak uses the bottom 16. Wording uses the disagreement between descriptions. Shuffled pairs different families within each skill. Match the three positive controls by the size of the score change on training data including the penalty. Low and high here give the smallest and largest eigenvalues of each frame. Repair is the earlier three-direction correction.",
        "",
        *table("Depth/Fit/Directions/Added factor/Size/Low/High", rows, 3),
        f'<a id="{GATE}"></a>',
        "",
        f"**Can we keep tool routing fixed while changing the answer?** [Protocol](ACTIVATIONS.md#{GATE}).",
        "",
        "Gated keeps the pooled winner’s group and uses the gain weights to choose a member. The training reversals connect YES, NO and UNKNOWN together and A with B. The four opening actions each stand alone. Gated-shuffled and gated-repair use the same routing with the indicated weights. Wrong-groups reassigns group membership. Changed actions and groups compare with pooled across all possible turns. Only earned observations can contribute to task success.",
        "",
        "Direction requires the correct shift in preference. Cross requires both answers to beat their counterpart, Pick requires both to beat every action and Finish also requires the correct opening. Phrasing columns score individual wordings. Right counts individual decisions and Pairs requires both sides. Gains and losses are paired. The 95% interval on the net change resamples 1,000 sets of family indices with all skills together. Primary tests use the independent nine-block model on pairs solved by the deliberating teacher in all three phrasings. Teacher comparisons appear when that budget is complete.",
        "",
        *held(r.OLD),
        *held(r.NEW),
        *physical(v.CPU),
        *physical(v.GPU),
    ]
