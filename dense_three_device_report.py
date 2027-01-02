"""Aggregate matched device interventions and separate physical trials from predictions."""

from statistics import fmean

import dense_three_device_serve as v
from dense_channel_report import table
from followups import row

m, f, t, n, a = v.m, v.f, v.t, v.n, v.a
p = f.patch
PATCH = "where-does-the-cpu-decision-diverge-from-the-gpu-decision"
CAL = "can-a-change-in-the-action-weights-correct-device-differences-on-new-inputs"
TITLE = "**Where does the CPU decision diverge from the GPU decision?**"


def panels():
    return [(m.first, d) for d in a.DEPTHS] + [(g, p.D) for g in (m.second, m.third)]


def milestones():
    for panel in p.PANELS:
        yield p.marker(panel)
    yield f.DONE
    for group, d in panels():
        yield m.ready(group, d)
        for s in a.TEST:
            yield m.studies.reference(group, s).marker(a.p.ref.LONG)
    yield v.marker(len(f.ARMS))


def patch_rows(panel, records, layers):
    scores = p.ranking(records, layers)
    entries = []
    for site in layers:
        for j, label in enumerate(("matched", "reversed")):
            before = after = kept = 0
            for _, base, changes in records:
                target = m.act(changes[p.D][0])
                old = m.act(base) == target
                new = m.act(changes[site][j]) == target
                before += old
                after += new
                kept += old and new
            cosine = fmean(data[0][site - 1] for data in records)
            entries.append(
                row(
                    panel,
                    site,
                    label,
                    len(records),
                    f"{cosine:.5f}",
                    before,
                    after,
                    after - kept,
                    before - kept,
                    f"{scores[site]:.4f}" if site != p.D else "direct",
                )
            )
    return entries


def patch_report():
    rows = []
    for panel in p.PANELS:
        if p.marker(panel).is_file():
            rows += patch_rows(panel, p.checked(panel), p.sites(panel))
    if not rows:
        return []
    return [
        "The original CPU state and GPU donor have the same prompt tokens. We replace just the last token at one site and rerun all following blocks. Reversed moves the same distance the other way. The signed score compares their squared errors against the GPU scores, with a positive value favoring the matched direction. Cosine measures the similarity of the two unmodified states. At block nine the donor feeds the action layer directly. These are training requests and earn no task credit. The run checked the unchanged prefix and exact restoration for every request.",
        "",
        *table(
            "Split/Block/Direction/Inputs/Cosine/Agreed before/After/Fixed/Broken/Signed score",
            rows,
            3,
        ),
    ]


def forecasts():
    predictions, agreements, shifts, retained, skills = [], [], [], [], []
    for group, d in panels():
        if not m.ready(group, d).is_file():
            continue
        name = m.studies.NAMES[group]
        results = m.compare(group, d)
        original = results[f.BASE]
        matched = results[f.MATCHED]
        ids = m.families(group)
        refs = {s: m.studies.reference(group, s) for s in a.TEST}
        teacher = None
        if all(r.marker(a.p.ref.LONG).is_file() for r in refs.values()):
            teacher = m.b.outcomes(
                {s: r.checked(a.p.ref.LONG) for s, r in refs.items()}, a.TEST, a.q.N
            )
        for arm, (same, changed, uncertain, right, pairs) in results.items():
            predictions.append(
                row(
                    name,
                    d,
                    arm,
                    len(same),
                    changed,
                    uncertain,
                    len(right),
                    len(pairs),
                    *(sum(k == skill for k, _ in pairs) for skill in a.q.SKILLS),
                )
            )
            if arm != f.MATCHED:
                agreements.append(
                    row(name, d, arm, *m.difference(same, matched[0], ids))
                )
            if arm != f.BASE:
                shifts.append(
                    row(name, d, arm, *m.b.difference(original[4], pairs, a.q.N))
                )
            if teacher is not None:
                tr, tp = teacher
                retained.append(
                    row(
                        name,
                        d,
                        arm,
                        len(tr),
                        len(tr & right),
                        len(tr - right),
                        len(tp),
                        len(tp & pairs),
                        len(tp - pairs),
                        len(pairs - tp),
                    )
                )
                for skill in a.q.SKILLS:
                    solved = {key for key in tp if key[0] == skill}
                    skills.append(
                        row(
                            name,
                            d,
                            arm,
                            skill,
                            len(solved),
                            len(solved & pairs),
                            len(solved - pairs),
                        )
                    )
    return [
        "The original row uses exported GPU scores. The other rows predict GPU scores with the correction folded into the weights. Agreement is with the original CPU replay across all 1,152 requests, including potential tool responses. Changed counts differences from the original GPU choice. Uncertain counts winners that storing the weights in float32 might change. Task results require all three wordings and any necessary opening actions. There are 336 decisions and 168 pairs per set.",
        "",
        *table(
            "Set/Blocks/Edit/Agree/Changed/Uncertain/Right/Pairs/Math/Order/Riddle/Grid/Reading/Lookup/Game",
            predictions,
            3,
        ),
        "Agreement of the matched correction compared with each reference. Each 95% interval uses 1,000 whole-family resamples with each index kept together across skills, turns and phrasings.",
        "",
        *table("Set/Blocks/Reference/Kept/Gained/Lost/Net/Low/High", agreements, 3),
        "Complete pairs gained and lost by each correction against the original GPU run. The same family grouping applies.",
        "",
        *table("Set/Blocks/Edit/Kept/Gained/Lost/Net/Low/High", shifts, 3),
        "Overlap with the deliberating 120B teacher. Extra pairs are outside the teacher successes.",
        "",
        *table(
            "Set/Blocks/Edit/Teacher right/Kept/Lost/Teacher pairs/Kept/Lost/Extra pairs",
            retained,
            3,
        ),
        *table("Set/Blocks/Edit/Skill/Teacher pairs/Kept/Lost", skills, 4),
    ]


def deployment():
    if not v.marker(len(f.ARMS)).is_file():
        return []
    costs, behavior = [], []
    records = v.validate(v.GPU)
    for arm, (info, series, sec, rss, matched, error) in records.items():
        costs.append(
            row(
                arm,
                info["parameters"] + n.K * (n.D + 1),
                info["bytes"] + n.HEAD,
                f"{sec:.3f}",
                f"{1000 * sec / 1152:.2f}",
                f"{rss:.1f}",
                matched,
                f"{error:.3g}",
            )
        )
        right, pairs = m.b.outcomes(series, a.TEST, a.q.N)
        _, tp = m.b.outcomes(
            {s: m.studies.reference(m.first, s).checked(a.p.ref.LONG) for s in a.TEST},
            a.TEST,
            a.q.N,
        )
        behavior.append(
            row(
                arm,
                len(right),
                len(pairs),
                len(tp),
                len(tp & pairs),
                len(tp - pairs),
                *(sum(k == skill for k, _ in tp & pairs) for skill in a.q.SKILLS),
            )
        )
    return [
        "Independent nine-block GPU execution on exploration A. Each run includes repeat checks. Matched counts agreement with predicted actions out of 1,152. Peak RSS measures host memory. Error is the maximum absolute score difference. The original deployment reproduced every score after rollback. Skill columns count retained teacher pairs.",
        "",
        *table(
            "Edit/Parameters/Bytes/Seconds/ms per request/RSS MiB/Matched/Error",
            costs,
            1,
        ),
        *table(
            "Edit/Right/Pairs/Teacher pairs/Kept/Lost/Math/Order/Riddle/Grid/Reading/Lookup/Game",
            behavior,
            1,
        ),
    ]


def report():
    if not f.DONE.is_file() and not p.marker(p.PROBE).is_file():
        return []
    out = [
        TITLE + f" [Protocol](ACTIVATIONS.md#{PATCH}).",
        "",
        f'<a id="{PATCH}"></a>',
        "",
        "In the pooled model we compare identical requests across the original CPU capture, the deployed GPU file and controlled substitutions. The CPU capture uses the same prefix of the 11-block model. The GPU run uses each physical cut. The matched CPU checks test whether reading the prefix reproduces the physical CPU decisions.",
        "",
        *patch_report(),
    ]
    if not f.DONE.is_file():
        return out
    fits = []
    for d in a.DEPTHS:
        for arm in f.ARMS:
            _, _, bounds, agree = f.entry(d, arm)
            fits.append(row(d, arm, agree, f"{max(bounds):.3g}"))
    return [
        *out,
        "**Can a change in the action weights correct device differences on new inputs?**"
        + f" [Protocol](ACTIVATIONS.md#{CAL}).",
        "",
        f'<a id="{CAL}"></a>',
        "",
        "Predict the difference between CPU and GPU scores from the GPU scores on 384 training prompts. Compare the matched prediction with a mean adjustment, permuted targets and the opposite direction. Each edit changes the same nine rows with no added parameters. The error bound accounts for float32 storage of those rows on a unit-length activation.",
        "",
        *table("Blocks/Edit/Training agreement/Max bound", fits, 2),
        *forecasts(),
        *deployment(),
    ]
