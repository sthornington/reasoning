"""Aggregate the paired calibration experiment without exporting examples or gain vectors."""

from statistics import mean

import dense_compare_trial as t
import dense_joint_report as prior
import dense_recall_report as recall
from dense_channel_report import table
from followups import row

c, s, j, f = t.c, t.s, t.j, t.fit
START = "**Can the final gains expose a comparison already present in the student?**"


def stats(rows, keys):
    if len(rows) != s.N or len(keys) != s.N or s.a.paired(set(keys)) != (48, 48, 24):
        raise ValueError("Unbalanced comparison panel")
    m = [z[4] - z[5] for z in rows]
    choices = [c.trace.winner(z) for z in rows]
    a, b = c.trace.x.TARGETS[4:6]
    hit = {
        k for k, v in zip(keys, choices, strict=True) if v == (a if k[1] == k[2] else b)
    }
    coefficients = [
        mean(x * v for x, v in zip(m, signs, strict=True))
        for signs in zip(
            *[(1, 2 * i - 1, 2 * h - 1, (2 * i - 1) * (2 * h - 1)) for _, i, h in keys]
        )
    ]
    return [
        *(f"{z:.4f}" for z in coefficients),
        choices.count(a),
        choices.count(b),
        len(hit),
        *s.a.paired(hit),
    ]


def constant(keys):
    tests = []
    for w in (j.NARROW, j.WIDE):
        values = c.prior(w)
        bias = mean(v[4] - v[5] for v in values[: s.N])
        z = [list(v) for v in values[s.N : 2 * s.N]]
        before = stats(z, keys[s.N :])
        for v in z:
            v[4] -= bias / 2
            v[5] += bias / 2
        after = stats(z, keys[s.N :])
        tests.append(row(w, f"{bias:.6g}", *before[-4:], *after[-4:]))
    return tests


def native():
    keys = [r[0] for r in s.cases()[1]]
    sizes, checks, metrics = [], [], []
    base = c.checked(c.BASE, verify=True)
    before = base["rows"]
    old = c.prior(c.W)
    differences = sum(
        c.trace.winner(x) != c.trace.winner(y) for x, y in zip(old, before, strict=True)
    )
    doc = f.checked(verify=True)
    for label in (t.WIDE, c.BASE, *c.MODES):
        if label == t.WIDE:
            data = c.prior(j.WIDE)
        else:
            trace = c.checked(label, verify=True)
            data = trace["rows"]
            if label in c.MODES:
                info = c.identity(label)
                sizes.append(
                    row(
                        label,
                        info["parameters"],
                        info["bytes"],
                        *(f"{x:.6g}" for x in doc["measure"][label]),
                    )
                )
                changes = doc["effect"][label]
                for split, start, end in (
                    ("fit", 0, s.N),
                    ("check", s.N, 2 * s.N),
                    ("guard", 2 * s.N, c.SIZE),
                ):
                    err = []
                    flips = 0
                    for i in range(start, end):
                        x, y = before[i], data[i]
                        err.extend(
                            abs((y[k + 4] - x[k + 4]) - changes[i][k]) for k in range(4)
                        )
                        flips += c.trace.winner(x) != c.trace.winner(y)
                    checks.append(
                        row(
                            label,
                            split,
                            end - start,
                            flips,
                            f"{mean(err):.5g}",
                            f"{max(err):.5g}",
                        )
                    )
        for split, z in (("fit", 0), ("check", s.N)):
            metrics.append(
                row(label, split, *stats(data[z : z + s.N], keys[z : z + s.N]))
            )
    c.checked(c.RESET, verify=True)
    return [
        START
        + " [Method](ACTIVATIONS.md#can-the-student-already-combine-the-two-clues). Parent is the 3.25B source. Eight is the unmodified 2.98B student. Center removes the mean training margin. Self and Transfer keep the interaction estimated separately for each name from Eight or Parent respectively. Direct copies the Parent margin. We fit each edit to training cases only. Reload matched the original binary trace.",
        "",
        "Offline diagnostic on the earlier 96 held questions. Subtract the mean training margin from the difference between YES and NO, keeping their sum fixed. All other logits stay fixed. This calculation cannot predict changes in citations.",
        "",
        *table(
            "File/Bias/Right/Opposite/Swapped/All/New right/New opposite/New swapped/New all",
            constant(keys),
            1,
        ),
        f"The new and old probes differed on {differences} of 256 leading tokens. Mean, Measurement, Wording and Joint are the four average signed components of the YES minus NO margin. Joint is positive when the two inputs combine in the right direction on average. Each split contains 96 questions, 48 pairs of each kind and 24 groups of four. This table concerns the first token only.",
        "",
        *table(
            "File/Split/Mean/Measurement/Wording/Joint/YES/NO/Right/Opposite/Swapped/All",
            metrics,
            2,
        ),
        "Changes to the final normalization gains. The first two norms measure the relative edit. Fit RMSE measures the training margin against its target. Guard is the largest absolute predicted score shift over the four actions on unrelated prompts. Residual measures the projected gradient at the solution.",
        "",
        *table("Edit/Parameters/Bytes/L2/Maximum/Fit RMSE/Guard/Residual", sizes, 1),
        "Changes of leading token and absolute errors of the four predicted logit changes compared with actual native inference.",
        "",
        *table("Edit/Split/Prompts/Changed/Mean error/Max error", checks, 2),
    ]


def fresh():
    tests, changes, costs = [], [], []
    for m in t.ORDER[:-1]:
        outcomes, doc = t.checked(m)
        for k, (scores, hits) in zip(t.KINDS, outcomes, strict=True):
            tests.append(row(m, k, *scores))
            changes.append((k, m, recall.actions(hits)))
        costs.append(
            row(
                m,
                "fresh",
                f"{sum(doc['buffers'].values()):.2f}",
                f"{doc['seconds']:.2f}",
            )
        )
    contrast = []
    for k in t.KINDS:
        groups = {m: g for h, m, g in changes if h == k}
        for m, a in groups.items():
            for target in (c.BASE, "transfer"):
                if target == m:
                    continue
                b = groups[target]
                contrast.append(
                    row(
                        k, m, target, len(a), len(b), len(a & b), len(b - a), len(a - b)
                    )
                )
    robust = {}
    for m in t.ORDER[:-1]:
        left, right = [g for _, name, g in changes if name == m]
        robust[m] = {i for i, z in left & right if z == 1 and (i, 0) in left & right}
    complete = []
    for m, good in robust.items():
        for ref in (c.BASE, t.WIDE):
            if ref == m:
                continue
            previous = robust[ref]
            complete.append(
                row(
                    m,
                    ref,
                    len(previous),
                    len(good),
                    len(previous & good),
                    len(good - previous),
                    len(previous - good),
                )
            )
    lines = [
        "Generated decisions on 24 new names. The two wordings use identical records. Each row covers 96 questions with both citations required for a correct answer. Opposite and Swapped count pairs out of 48. All counts complete groups out of 24. Reload restored all original decisions.",
        "",
        *table(
            "File/Form/Extra/Answers/Citations/Verdict/Correct/Opposite/Swapped/All",
            tests,
            2,
        ),
        "Gains and losses on opposite pairs when moving from the first file to the second.",
        "",
        *table("Form/From/To/Before/After/Both/Gained/Lost", contrast, 3),
        "A stricter check counts each name once and requires all eight correct responses across both wordings. Gains and losses are relative to the indicated reference.",
        "",
        *table("File/Reference/Before/After/Both/Gained/Lost", complete, 2),
    ]
    return lines, costs


def reasoning():
    import dense_compare_reason as r

    done = [m for m in r.ORDER if r.stage().marker(c.W, m).is_file()]
    if not done:
        return []
    bench = r.d.draw().suite()
    study = bench.dataset()
    qs = study[0][0]
    draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
    gold = prior.old.prior.earlier.split(bench.teacher(study), draws)
    tests, costs = [], []
    scores = {}
    for m in (t.WIDE, c.BASE, *done):
        if m in (c.BASE, t.WIDE):
            engine = t.t.prior.stage().runner()
            w, mode = (j.WIDE if m == t.WIDE else c.W), t.t.u.PACK
        else:
            engine = r.stage().runner()
            w, mode = c.W, m
        _, runs, docs = engine.checked(w, mode, study)
        scores[m], same, _ = prior.old.audit.result(runs, docs, draws)
        for order, doc in docs.items():
            costs.append(
                row(
                    m,
                    order,
                    *prior.old.prior.parallel.cost(doc),
                    "yes" if same else "no",
                )
            )
    for m in done:
        for k, hits in scores[m].items():
            for ref in (c.BASE, t.WIDE):
                tests.append(
                    row(
                        m,
                        ref,
                        k,
                        len(gold[k]),
                        len(hits),
                        *prior.retained(scores[ref][k], hits, gold[k]),
                    )
                )
    return [
        "Separate reasoning and game results. Each success requires both request orders. The final six columns compare retention of teacher successes.",
        "",
        *table(
            "Edit/Reference/Skill/Teacher/Solved/Before/After/Both/Gained/Lost/Neither",
            tests,
            3,
        ),
        "Reported buffers and timed calls. Repeat checks agreement across the two orders.",
        "",
        *table("File/Order/MiB/Seconds/Tokens/Repeat", costs, 2),
    ]


def report():
    if not c.marker(c.RESET).exists():
        return []
    lines = native()
    if not t.marker(c.RESET).exists():
        return lines
    t.checked(c.RESET)
    held, costs = fresh()
    lines += held
    if t.marker(c.RESET, t.TOOLS).exists():
        import dense_report

        t.tool_checked(c.RESET)
        out = []
        gold = dict(dense_report.teacher()[1])
        ref = t.tool_checked(c.BASE)[0]
        for m in t.ORDER[:-1]:
            scores, doc = t.tool_checked(m)
            for k in ("search", "reading"):
                out.append(
                    row(
                        m,
                        k,
                        len(gold[k]),
                        len(scores[k]),
                        *prior.retained(ref[k], scores[k], gold[k]),
                    )
                )
            data = doc["data"]
            costs.append(
                row(
                    m,
                    "tools",
                    f"{sum(data['buffers'].values()):.2f}",
                    f"{sum(data[z]['seconds'] for z in ('first', 'second')):.2f}",
                )
            )
        lines += [
            "Autonomous searches and supplied readings. Solved includes all successes. The final six columns compare teacher successes retained by Eight and by the indicated file. The original search histories repeated in full on reload.",
            "",
            *table(
                "File/Panel/Teacher/Solved/Before/After/Both/Gained/Lost/Neither",
                out,
                2,
            ),
        ]
    return lines + [
        "Reported server buffers and elapsed evaluation calls.",
        "",
        *table("File/Panel/MiB/Seconds", costs, 2),
        *reasoning(),
    ]
