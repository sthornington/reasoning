"""Aggregate evidence for availability edits, with the third set reserved for replication."""

import dense_three_action_exit_report as b
import dense_three_response_support_serve as v
from dense_channel_report import table
from followups import row

f, h, a = v.f, v.h, v.a
r, q, p = h.r, a.q, a.p
TITLE = "**Can the weights learn which actions are available?**"
ANCHOR = "can-the-weights-learn-which-actions-are-available"
NAMES = {r.OLD: "Exploration A", r.NEW: "Exploration B", h.FRESH: "Reserved test"}
BASE = (f.m.BASE, f.PLAIN)
PRIMARY = (f.z.BOOST, f.LEARNED)


def reference(cohort, s):
    if cohort == r.OLD:
        return a.fresh().reference(s)
    if cohort == r.NEW:
        return r.panel.cohort().reference(s)
    if cohort != h.FRESH:
        raise ValueError("Unknown support comparison")
    return h.panel.stage().cohort().reference(s)


def milestones():
    yield f.DONE
    for group in h.ALL:
        for s in a.TEST:
            yield h.marker(group, s)
            for mode in p.ref.MODES:
                yield reference(group, s).marker(mode)
    for device in v.CPU, v.GPU:
        yield v.marker(device, len(v.ORDER))


def changes(wins, count):
    records = []
    for key in wins:
        base, method = key
        refs = []
        if method != f.PLAIN and (base, f.PLAIN) in wins:
            refs.append((base, f.PLAIN))
        if key != BASE and BASE not in refs:
            refs.append(BASE)
        if key == PRIMARY:
            refs.append((f.z.BOOST, f.CONTROL))
        for ref in refs:
            records.append(row(*key, *ref, *b.difference(wins[ref], wins[key], count)))
    return table(
        "Start/Change/Reference/Change/Kept/Gained/Lost/Net/Low/High", records, 4
    )


def teacher_comparison(group, count, results):
    lines = []
    refs = {s: reference(group, s) for s in a.TEST}
    for mode in p.ref.MODES:
        if not all(v.marker(mode).is_file() for v in refs.values()):
            continue
        right, solved = b.outcomes(
            {s: v.checked(mode) for s, v in refs.items()}, a.TEST, count
        )
        totals, skills = [], []
        kept = {}
        for key, (answers, pairs) in results.items():
            kept[key] = solved & pairs
            totals.append(
                row(
                    *key,
                    len(right),
                    len(right & answers),
                    len(right - answers),
                    len(solved),
                    len(kept[key]),
                    len(solved - pairs),
                    len(pairs - solved),
                )
            )
            for k in q.SKILLS:
                group_pairs = {item for item in solved if item[0] == k}
                skills.append(
                    row(
                        *key,
                        k,
                        len(group_pairs),
                        len(group_pairs & pairs),
                        len(group_pairs - pairs),
                    )
                )
        lines.extend(
            [
                f"Teacher retention under the {mode} budget. Net changes below use only the pairs solved by the 120B teacher in every wording.",
                "",
                *table(
                    "Start/Change/Right/Kept/Lost/Pairs/Kept/Lost/Extra pairs",
                    totals,
                    2,
                ),
                *changes(kept, count),
                *table("Start/Change/Skill/Teacher pairs/Kept/Lost", skills, 3),
            ]
        )
    return lines


def summarize(group, forms, count, data):
    totals = []
    turns = []
    outcomes = {}
    for key, series in data.items():
        right, pairs = b.outcomes(series, forms, count)
        outcomes[key] = right, pairs
        singles = [len(b.outcomes(series, [s], count)[1]) for s in forms]
        totals.append(
            row(
                *key,
                *singles,
                len(right),
                len(pairs),
                *(sum(k == skill for k, i in pairs) for skill in q.SKILLS),
            )
        )
        for k in q.INTERACTIVE:
            opened = {
                i
                for i in range(count)
                if all(series[s][0][k, i, j][0] for s in forms for j in (0, 1))
            }
            done = sum(k == skill for skill, i in pairs)
            turns.append(row(*key, k, count - len(opened), len(opened) - done, done))
    lines = [
        *table(
            "Start/Change/"
            + "/".join(forms)
            + "/Right/Pairs/Arithmetic/Order/Riddle/Grid/Reading/Lookup/Game",
            totals,
            2,
        ),
        *changes({k: v[1] for k, v in outcomes.items()}, count),
        *table(
            "Start/Change/Skill/Failed opening/Failed after opening/Complete", turns, 3
        ),
    ]
    if tuple(forms) == tuple(a.TEST):
        lines += teacher_comparison(group, count, outcomes)
    return lines


def held(group):
    forms = [s for s in a.TEST if h.marker(group, s).is_file()]
    if not forms:
        return []
    frames = {s: h.checked(group, s) for s in forms}
    data = {}
    diagnostics = []
    for key in frames[forms[0]]:
        data[key] = {s: frames[s][key][0] for s in forms}
        invalid, changed = [sum(frames[s][key][i] for s in forms) for i in (1, 2)]
        worst = max(frames[s][key][3] for s in forms)
        diagnostics.append(
            row(*key, 384 * len(forms), invalid, changed, f"{worst:.3g}")
        )
    return [
        f"**{NAMES[group]}** with {len(forms)} of 3 phrasings verified. Invalid counts choices outside the observed training set for that instruction and turn. Changed preference and maximum margin error compare YES against NO with the same unedited starting rows on each input. These counts include unearned second turns. Rollback recovered every original score.",
        "",
        *table(
            "Start/Change/Requests/Invalid/Changed preference/Max margin error",
            diagnostics,
            2,
        ),
        *summarize(group, forms, q.N, data),
    ]


def physical(device):
    if not v.marker(device, len(v.ORDER)).is_file():
        return []
    rows = v.validate(device)
    count = v.stage().sample(device)
    inputs = len(v.stage().inputs(device))
    costs = []
    data = {}
    for key, (info, series, seconds, rss, matched, error) in rows.items():
        costs.append(
            row(
                *key,
                info["parameters"] + v.n.K * (v.n.D + 1),
                info["bytes"] + v.n.HEAD,
                f"{seconds:.3f}",
                f"{1000 * seconds / inputs:.1f}",
                f"{rss:.1f}",
                inputs,
                matched,
                f"{error:.3g}",
            )
        )
        data[key] = series
    return [
        f"**Physical {device.upper()} trial** on {count} reserved families per skill. The standalone files include one nine-row action layer. Timing includes repeat checks and peak memory measures host RSS. Original scores reproduced on rollback.",
        "",
        *table(
            "Start/Change/Parameters/Bytes/Seconds/ms per request/RSS MiB/Inputs/Same as replay/Max error",
            costs,
            2,
        ),
        *summarize(h.FRESH, a.TEST, count, data),
    ]


def report():
    if not f.DONE.is_file():
        return []
    models = f.checked()
    worst = max(v[1] for v in models.values())
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Both exploration panels were inspected before this test. The reserved families have no identical requests in those panels or the training data. They use the same generators and familiar wordings. The primary comparison requires the amplified nine-block model with learned availability to retain more consistent deliberating teacher pairs than pooled, gain alone and the shuffled control.",
        "",
        f"Use the 993 earlier teacher actions to determine which actions appeared under each of six combinations of instruction and turn. Learned adds one score for likely availability to each action. Shuffled reassigns those targets across training examples. Maximum error compared with adding scores separately on training requests was {worst:.3g}. The interface condition imposes the observed set as an external rule at inference. Only the learned and shuffled edits fold the availability scores into the existing weights.",
        "",
        "The wording columns count pairs within a single phrasing. Right and Pairs count individual decisions and complete pairs respectively across every available phrasing. Each skill counts complete pairs. Intervals resample 1,000 sets of family indices with all skills together and show the middle 95% of net changes. Teacher tables require all three wordings for the given budget.",
        "",
        *(line for group in h.ALL for line in held(group)),
        *physical(v.CPU),
        *physical(v.GPU),
    ]
