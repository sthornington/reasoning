"""Publish aggregate teacher losses and deployment measurements for the four exits."""

import math
import random
import struct

import dense_three_action_exit_replay as replay
from dense_channel_report import table
from followups import row

t, a, f, n, p, q = replay.trial, replay.a, replay.f, replay.n, replay.p, replay.q
TITLE = "**How early can a teacher decision survive a physical cut?**"
ANCHOR = "how-early-can-a-teacher-decision-survive-a-physical-cut"


def milestones():
    yield a.marker(a.DEV[-1])
    for stage in f.STAGES:
        yield f.marker(stage)
    for dev in t.CPU, t.GPU:
        yield t.marker(dev, len(t.settings(dev)))
    for s in a.TEST:
        yield replay.marker(s)
        for mode in p.ref.MODES:
            yield a.fresh().reference(s).marker(mode)
            yield a.r.reference(s).marker(mode)


def outcomes(values, forms, count):
    if not forms:
        raise ValueError("Empty comparison")
    wins = []
    for s in forms:
        result = values[s][0]
        keys = {(k, i, v) for k in q.SKILLS for i in range(count) for v in (0, 1)}
        if not keys <= set(result):
            raise ValueError("Missing outcomes")
        wins.append({key for key in keys if result[key][1]})
    right = set.intersection(*wins)
    return right, {(k, i) for k, i, v in right if v == 0 and (k, i, 1) in right}


def decompose(questions, scores):
    """Use both alternatives for offline diagnostics only."""
    idx = dict(zip(p.all_requests(questions), scores, strict=True))
    result = [set() for _ in range(4)]
    for x, y in zip(questions[::2], questions[1::2], strict=True):
        if (
            (x.skill, x.pair, 0) != (y.skill, y.pair, x.version)
            or y.version != 1
            or x.target == y.target
        ):
            raise ValueError("Unpaired decisions")
        vx, vy = [idx[q.follow(v) if v.move else (v.system, v.user)] for v in (x, y)]
        i, j = p.ACTIONS.index(x.target), p.ACTIONS.index(y.target)
        lft, rgt = vx[i] - vx[j], vy[j] - vy[i]
        picked = f.c.orig.act(vx)[0] == x.target and f.c.orig.act(vy)[0] == y.target
        opened = not x.move or f.c.orig.act(idx[x.system, x.user])[0] == x.move
        for group, ok in zip(
            result,
            (lft + rgt > 0, min(lft, rgt) > 0, picked, picked and opened),
            strict=True,
        ):
            if ok:
                group.add((x.skill, x.pair))
    if not result[3] <= result[2] <= result[1] <= result[0]:
        raise ValueError("Inconsistent response stages")
    return result


def earlier():
    old = a.previous
    old.checked(old.fit.RESET)
    raw = old.marker(old.fit.BASE).with_suffix(".bin").read_bytes()
    scores = list(n.FLOATS.iter_unpack(raw[: 1152 * n.FLOATS.size]))
    stages = [
        decompose(a.r.panel(s), scores[384 * j : 384 * (j + 1)])
        for j, s in enumerate(a.TEST)
    ]
    steps = [set.intersection(*v) for v in zip(*stages, strict=True)]
    if steps[-1] != outcomes(old.checked(old.fit.BASE)[0], a.TEST, q.N)[1]:
        raise ValueError("Missed first action")
    rows = []
    for mode in p.ref.MODES:
        refs = {s: a.r.reference(s) for s in a.TEST}
        if not all(v.marker(mode).exists() for v in refs.values()):
            continue
        _, pairs = outcomes({s: v.checked(mode) for s, v in refs.items()}, a.TEST, q.N)
        for k in (*q.SKILLS, "all"):
            group = {v for v in pairs if k == "all" or v[0] == k}
            rows.append(row(mode, k, len(group), *(len(v & group) for v in steps)))
    return [
        "Exploratory diagnosis of the earlier replication. Start with pairs the 120B teacher solved in all three phrasings. For the original 11-block GPU policy require each condition across all three. Direction means changing the evidence moved the margin between the two correct alternatives the right way. Cross means that both requests preferred their own answer. Pick means both won against all nine actions. Finish also requires the correct first action to earn the observation. The earlier columns inspect saved states, including turns the student could not reach alone.",
        "",
        *table("Teacher/Skill/Pairs/Direction/Cross/Pick/Finish", rows, 2),
    ]


def difference(before, after, count):
    deltas = [
        sum(int((k, i) in after) - int((k, i) in before) for k in q.SKILLS)
        for i in range(count)
    ]
    rng = random.Random(240851)
    draws = sorted(sum(rng.choices(deltas, k=count)) for _ in range(1000))
    return (
        len(before & after),
        len(after - before),
        len(before - after),
        sum(deltas),
        draws[24],
        draws[974],
    )


def evaluate(device, data, forms, count, ref):
    summary, teachers, skills, changes = [], [], [], []
    models = {key: outcomes(v, forms, count) for key, v in data.items()}
    for (d, arm), (right, both) in models.items():
        summary.append(
            row(
                device,
                d,
                arm,
                len(right),
                len(both),
                *(sum(k == skill for k, _ in both) for skill in q.SKILLS),
            )
        )
        for base in [
            (11, arm) if d != 11 else None,
            (d, f.POOL) if arm in (f.SIGNAL, f.SHAM) else None,
        ]:
            if base:
                changes.append(
                    row(
                        device, d, arm, *base, *difference(models[base][1], both, count)
                    )
                )
    for mode in p.ref.MODES:
        if not all(ref(s).marker(mode).exists() for s in forms):
            continue
        tr, tp = outcomes({s: ref(s).checked(mode) for s in forms}, forms, count)
        for (d, arm), (right, both) in models.items():
            teachers.append(
                row(
                    device,
                    d,
                    arm,
                    mode,
                    len(tr),
                    len(right & tr),
                    len(tr - right),
                    len(tp),
                    len(both & tp),
                    len(tp - both),
                    len(both - tp),
                )
            )
            for skill in q.SKILLS:
                group = {v for v in tp if v[0] == skill}
                skills.append(
                    row(
                        device,
                        d,
                        arm,
                        mode,
                        skill,
                        len(group),
                        len(group & both),
                        len(group - both),
                    )
                )
    return [
        *table(
            "Run/Depth/Fit/Right/Pairs/Arithmetic/Order/Riddle/Grid/Reading/Lookup/Game",
            summary,
            3,
        ),
        *table(
            "Run/Depth/Fit/Base depth/Base fit/Kept/Gained/Lost/Net/Low/High",
            changes,
            5,
        ),
        *table(
            "Run/Depth/Fit/Teacher/Right/Kept/Lost/Pairs/Kept/Lost/Extra pairs",
            teachers,
            4,
        ),
        *table("Run/Depth/Fit/Teacher/Skill/Pairs/Kept/Lost", skills, 5),
    ]


def reproduce():
    """Rebuild every pilot logit from the longer student's intermediate states."""
    if not all(a.marker(s).exists() for s in a.DEV):
        return []
    feature = struct.Struct(f"<{n.D}f")
    layer = struct.Struct(f"<{n.D + 1}f")
    rows = []
    for i, (d, arm) in enumerate(t.settings(t.CPU)):
        weights = list(layer.iter_unpack(f.head(d, arm).read_bytes()[4:]))
        scores = t.marker(t.CPU, i).with_suffix(".bin").read_bytes()
        seen = matches = 0
        delta = 0.0
        for s in a.DEV:
            ids = {key: j for j, key in enumerate(a.requests(s))}
            with a.checked(s)[0].open("rb") as src:
                for key in p.all_requests(t.rows(t.CPU, s)):
                    src.seek(
                        (len(a.SITES) * ids[key] + a.DEPTHS.index(d)) * feature.size
                    )
                    state = feature.unpack(src.read(feature.size))
                    norm = math.sqrt(sum(x * x for x in state))
                    want = [
                        sum(x * y for x, y in zip(state, w[:-1], strict=True)) / norm
                        + w[-1]
                        for w in weights
                    ]
                    got = n.FLOATS.unpack_from(scores, seen * n.FLOATS.size)
                    matches += int(f.c.orig.act(want) == f.c.orig.act(got))
                    delta = max(
                        delta, max(abs(x - y) for x, y in zip(want, got, strict=True))
                    )
                    seen += 1
        if seen != len(t.inputs(t.CPU)):
            raise ValueError("Incomplete deployment comparison")
        rows.append(row(d, arm, seen, matches, seen - matches, f"{delta:.3g}"))
    return [
        "For each CPU pilot request, recompute all nine scores directly from the saved intermediate activation of the 11-block file. Compare with the standalone model at that depth. This includes potential second turns for which the first action was incorrect. Maximum error is the largest absolute difference in any score.",
        "",
        *table("Depth/Fit/Requests/Same action/Changed/Maximum error", rows, 2),
    ]


def physical(device):
    if not t.marker(device, len(t.settings(device))).is_file():
        return []
    records = t.validate(device)
    costs = []
    for (d, arm), (info, results, seconds, rss) in records.items():
        turns = sum(len(v[1]) + len(v[2]) for v in results.values())
        queries = len(t.inputs(device))
        costs.append(
            row(
                device,
                d,
                arm,
                info["parameters"] + n.K * (n.D + 1),
                info["bytes"] + n.HEAD,
                turns,
                queries,
                f"{seconds:.3f}",
                f"{1000 * seconds / queries:.1f}",
                f"{rss:.1f}",
            )
        )
    desc = (
        "CPU pilot on the first three earlier families per skill, two descriptions. Each row covers 42 decisions and 21 pairs. The single fit predates use of these particular cases as calibration."
        if device == t.CPU
        else "GPU deployment on 24 independent families per skill, all three descriptions. Each row covers 336 decisions and 168 pairs."
    )
    return [
        desc
        + " Each run precomputes all possible turns. Only earned turns contribute to the score. Timings include repeat checks and are divided by unique requests. Peak RSS measures host memory. Sizes include one deployed action layer. Every original score matched after rollback.",
        "",
        *table(
            "Run/Depth/Fit/Parameters/Bytes/Earned turns/Requests/Seconds/ms per request/Peak RSS MiB",
            costs,
            3,
        ),
        *evaluate(
            device,
            {key: v[1] for key, v in records.items()},
            t.forms(device),
            t.sample(device),
            p.reference if device == t.CPU else a.fresh().reference,
        ),
    ]


def held():
    rows = []
    known = [s for s in a.TEST if replay.marker(s).is_file()]
    if not known:
        return []
    records = {s: replay.checked(s) for s in known}
    for s, (_, effects) in records.items():
        rows.extend(row(s, *v) for v in effects)
    head = [
        "Exchange the indicated components of paired normalized states in the pooled fit. Oriented follows consistently changed teacher decisions. Random-sign changes their signs independently. Complement exchanges everything outside the oriented directions. Correct counts both final actions before exchange. Flipped counts complete reversals among them. Moved counts all pairs with both margins moving toward the other action. These are offline final-turn interventions.",
        "",
        *table("Form/Depth/Component/Skill/Correct/Flipped/Moved", rows, 4),
    ]
    if len(known) == len(a.TEST):
        data = {key: {s: records[s][0][key] for s in known} for key in replay.KEYS}
        head += [
            "Replay from stored CPU states of the 11-block export. Earlier exits use only the specified prefix’s terminal state. The replay compares all three phrasings on 24 fresh families per skill.",
            "",
            *evaluate("replay", data, known, q.N, a.fresh().reference),
        ]
    return head


def report():
    if not f.marker(f.BASE).is_file():
        return []
    f.checked(f.BASE)
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        *earlier(),
        "Single uses the original 324 deliberating teacher decisions. Pooled, oriented and random-sign use the same 993 usable teacher actions across three earlier panels. Seven skill columns count complete pairs. A pair requires correct responses to both changes in every listed phrasing. Gains and losses use the indicated reference student. The 95% intervals on net changes resample 1,000 sets of whole family indices with all skills together. The three-family pilot gives very limited uncertainty information.",
        "",
        *physical(t.CPU),
        *(reproduce() if t.marker(t.CPU, len(t.settings(t.CPU))).exists() else []),
        *held(),
        *physical(t.GPU),
    ]
