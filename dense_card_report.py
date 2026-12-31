"""Report verified single-model interventions with matched decisions and costs."""

import random
from collections import Counter

import dense_card_panel as panel
from followups import row

n = panel.engine
u, t = n.u, n.t
r = u.d.r
TITLE = (
    "### Can a single compact model use different channels before and after a lookup?"
)


def deployment():
    info = u.checked()
    rows = [
        row(
            k,
            ", ".join(map(str, rec["layers"])),
            f"{rec['parameters']:,}",
            f"{rec['bytes']:,}",
        )
        for k, rec in info.items()
    ]
    return [
        "The [shared model experiment](ACTIVATIONS.md#can-one-shared-model-support-both-the-opening-and-the-follow-up) retains all six wide layers of Contrast. Union adds the two other layers used in the two-exchange file. Restore adds the two best individual repairs on the first half of the name test. Low uses the two lowest repairs. Damage adds the two most damaging individual cuts. All choices were among the 12 adapted layers narrowed in Contrast. The adapter is included in each total.",
        "",
        "| File | Wide layers | Parameters | Bytes |",
        "|---|---|---:|---:|",
        *rows,
        "",
        f"The four rules produced {len({a['model'] for a in info.values()})} distinct base files. Layers are numbered from zero. The static union can run without the switching program. The other union policies run with one resident base and adapter. At most four layers change their gate rows, according to whether an earlier call has been made. Always-c and always-x suppress the same channels throughout to approximate Contrast and the two-exchange file respectively. Forward uses the two-exchange mask for the first decision and Contrast for later decisions. Reverse swaps the roles. Reset restores the static union and must repeat every action.",
        "",
    ]


def name(arm, role):
    return arm if role == n.STATIC else arm + " / " + role


def paired_changes(after, before, target, groups):
    added = (after - before) & target
    lost = (before - after) & target
    group = lambda k: (k[0], k[1][0])
    net = Counter(map(group, added))
    net.subtract(map(group, lost))
    if not set(net) <= set().union(*groups):
        raise ValueError("Unmatched exhibit")
    rng = random.Random(9123101)
    strata = [[net[k] for k in sorted(keys)] for keys in groups]
    estimates = sorted(
        sum(sum(rng.choices(v, k=len(v))) for v in strata) for _ in range(2000)
    )
    return (
        len(added),
        len(lost),
        len(added) - len(lost),
        f"{estimates[49]:+} to {estimates[1949]:+}",
    )


def comparisons(labels, golds):
    groups = [
        {("Search " + tag, q["name"]) for q in bench.panel()}
        for tag, bench in (("A", n.g.t.task), ("B", n.g))
    ]
    if list(map(len, groups)) != [12, 12]:
        raise ValueError("Changed catalogs")
    plans = [
        ((u.UNION, n.FORWARD), (u.UNION, k))
        for k in (n.REVERSE, n.ALWAYS_C, n.ALWAYS_X, n.STATIC)
    ]
    plans.extend(
        [((u.HEAL, n.STATIC), (k, n.STATIC)) for k in (u.LOW, u.DAMAGE, u.UNION)]
    )
    rows = []
    for a, b in plans:
        if not (a in labels and b in labels):
            continue
        for budget, teacher in zip((24, 768), golds, strict=True):
            delta = paired_changes(
                labels[a][0]["search"],
                labels[b][0]["search"],
                teacher["search"],
                groups,
            )
            rows.append(row(name(*a), name(*b), budget, *delta))
    if not rows:
        return []
    return [
        "Count the teacher's successful searches gained and lost by the first policy relative to the second. For the 95% intervals on the net count, resample 12 exhibit names with replacement in each catalog independently, keeping all questions from a name together. These 2,000 paired resamples describe variation across these development exhibits. They do not cover selection on similar data or transfer to another task.",
        "",
        "| First | Second | Teacher budget | Gained | Lost | Net | 95% interval |",
        "|---|---|---:|---:|---:|---:|---|",
        *rows,
        "",
    ]


def pairs(keys):
    return {
        (tag, who, what)
        for tag, (who, what, above) in keys
        if above and (tag, (who, what, False)) in keys
    }


def finish_kind(q, actions, catalog, book):
    e = n.g.e
    s = e.score(q, actions, catalog, 24, book)
    if not s["first"] or not s["sufficient"]:
        return "prior", None
    kind, key, _ = actions[-1]
    if kind != "answer":
        return "unfinished", None
    verdict, card, value = key.split()
    if card != q["card"] or float(value) != catalog[q["month"]]["magnitude"]:
        return "citation", None
    if s["correct"] != (verdict == e.target(q, catalog)):
        raise ValueError("Verdict inconsistency")
    minimal_path = s["lookups"] == len(e.NEEDS[q["need"]])
    if not s["correct"]:
        return "verdict", verdict if minimal_path else None
    if s["minimal"] != minimal_path:
        raise ValueError("Minimality mismatch")
    return ("solved", verdict) if s["minimal"] else ("extra", None)


def common_pairs(trials, target):
    if u.D not in trials:
        return []
    wide, benchmark, _ = trials[u.D]
    rows = []
    for title, (supported, solved, answers) in trials.items():
        if title == u.D:
            continue
        shared = target & wide & supported
        positive = sum(
            answers[tag, (who, what, True)] == answers[tag, (who, what, False)] == "YES"
            for tag, who, what in shared
        )
        rows.append(
            row(
                title,
                len(shared),
                len(shared & benchmark),
                len(shared & solved),
                len((shared & solved) - benchmark),
                len((shared & benchmark) - solved),
                positive,
            )
        )
    return [
        "Restrict each comparison to the same pairs where both files made the minimal calls and cited the correct card and measurement twice, and the 768-token teacher solved both questions. Gains and losses are relative to wide Dual. This selection isolates the remaining verdict gap on shared evidence. It excludes failures to reach that evidence.",
        "",
        "| File and policy | Shared pairs | Dual solved | File solved | Gained | Lost | File said YES twice |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def finishing(labels, golds):
    outcomes, paired = [], []
    trials = {}
    catalog = n.read(n.g.h.x.h.SNAPSHOT)
    target = golds[1]["search"]
    gold_pairs = [pairs(g["search"]) for g in golds]
    for (arm, role), (hits, doc) in labels.items():
        counts = Counter()
        answers = {}
        for suffix, bench, group in zip(
            ("A", "B"), (n.g.t.task, n.g), n.v.replay(doc, "direct"), strict=True
        ):
            for q, rec in zip(bench.panel(), group, strict=True):
                if rec["uid"] != q["uid"]:
                    raise ValueError("Wrong question")
                if q["need"] == "read":
                    continue
                key = ("Search " + suffix, (q["name"], q["condition"], q["above"]))
                kind, answer = finish_kind(q, rec["actions"], catalog, bench.book)
                if key in target:
                    counts[kind] += 1
                if answer is not None:
                    answers[key] = answer
        if counts.total() != len(target) or counts["solved"] != len(
            target & hits["search"]
        ):
            raise ValueError("Incorrect failure classification")
        title = name(arm, role)
        outcomes.append(
            row(
                title,
                len(target) - counts["prior"],
                *[
                    counts[k]
                    for k in ("solved", "extra", "verdict", "citation", "unfinished")
                ],
            )
        )
        supported = pairs(answers)
        ok = pairs(hits["search"])
        repeated = Counter(
            answers[tag, (who, what, True)]
            for tag, who, what in supported
            if answers[tag, (who, what, True)] == answers[tag, (who, what, False)]
        )
        if not ok <= supported or repeated.total() + len(ok) > len(supported):
            raise ValueError("Inconsistent pairs")
        trials[title] = supported, ok, answers
        paired.append(
            row(
                title,
                len(supported),
                repeated["YES"],
                repeated["NO"],
                len(supported) - repeated.total() - len(ok),
                len(ok),
                *(len(ok & reference) for reference in gold_pairs),
            )
        )
    return [
        "We examined final actions after a correct opening and sufficient evidence on searches the longer-budget teacher solved. Extra means a grounded correct answer with unnecessary calls. Wrong verdict requires the right card and measurement. A citation error takes priority over a simultaneous verdict error. Unfinished covers additional lookups without a final answer, invalid output and truncation.",
        "",
        "| File and policy | Reached evidence | Solved | Extra | Wrong verdict | Bad citation | Unfinished |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *outcomes,
        "",
        "As a separate reasoning check, pair all 192 searches by exhibit and evidence condition. Each pair asks complementary questions about the same measurement. Supported requires the exact calls and the correct citations in both versions. The next three columns count identical answers and two reversed but incorrect verdicts among supported pairs. Solved requires both decisions correct. The supported subset can differ across files.",
        "",
        f"| File and policy | Supported | YES twice | NO twice | Both wrong | Solved /96 | Kept at 24 /{len(gold_pairs[0])} | Kept at 768 /{len(gold_pairs[1])} |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *paired,
        "",
        *common_pairs(trials, gold_pairs[1]),
    ]


def cost(label, role, data):
    stats = data["runs"][role][n.ORDERS[0]]
    seconds = sum(stats["data"][key]["seconds"] for key in ("first", "second"))
    times = stats["changes"]
    # The final return to the full union occurs outside the last generation timer.
    if times:
        seconds += times[-1] * 1e-9
    return row(
        label,
        f"{sum(data['buffers'].values()):,.2f}",
        f"{data['working'] / (1 << 20):.2f}",
        len(times),
        f"{sum(times) / 1e6:.2f}",
        f"{seconds:.3f}",
        sum(stats["data"][key]["tokens"] for key in ("first", "second")),
    )


def schedules(labels, golds, year):
    baseline = (u.UNION, n.STATIC) if year else (u.C, n.STATIC)
    reference = labels[baseline][0]
    rows = []
    for (arm, role), (hits, _) in labels.items():
        for budget, teacher in zip((24, 768), golds, strict=True):
            for task, results in hits.items():
                rows.append(
                    row(
                        name(arm, role),
                        f"{task} · {budget}",
                        *r.broad.earlier.overlap(
                            teacher[task], reference[task], results
                        ),
                    )
                )
    return [
        "The task suffix gives the teacher budget per action. Gained and lost compare individual teacher successes against "
        + (
            "the static union." if year else "the physical Contrast cut on this runner."
        ),
        "",
        "| File and policy | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def matched(labels):
    if (u.UNION, n.STATIC) not in labels:
        return []
    rows = []
    for role, physical in ((n.ALWAYS_C, u.C), (n.ALWAYS_X, u.X)):
        direct, actual = labels[physical, n.STATIC]
        gated, rec = labels[u.UNION, role]
        diff = r.broad.different(
            n.v.replay(actual, "direct"), n.v.replay(rec, "direct")
        )
        rows.append(
            row(
                physical,
                diff,
                *[
                    len(a[task] - b[task])
                    for task in ("search", "reading")
                    for a, b in ((gated, direct), (direct, gated))
                ],
            )
        )
    calls = []
    for role, other in ((n.FORWARD, n.ALWAYS_C), (n.REVERSE, n.ALWAYS_X)):
        a, b = (n.v.replay(labels[u.UNION, key][1], "direct") for key in (role, other))
        calls.append(row(role, *n.cross.compare(a, b)))
    return [
        "Compare the constant gate interventions with the corresponding smaller physical files. Changed counts any action or token-count difference on a complete path. Gains and losses count all successes relative to the physical file.",
        "",
        "| Physical file | Changed /240 | Search gains | Search losses | Reading gains | Reading losses |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "For each switching policy compare against using its finishing mask throughout. The opening call needs the same tool and key to count as matched. Matching calls must then yield identical continuations.",
        "",
        "| Policy | Opening lookups | Matched | Changed afterward |",
        "|---|---:|---:|---:|",
        *calls,
        "",
    ]


def tool_results(teachers, year=False):
    files = (u.UNION, u.D, u.HEAL, u.LOW, u.DAMAGE) if year else n.FILES
    if not n.marker(files[0], year).exists():
        return []
    labels = {}
    costs = []
    for arm in files:
        if not n.marker(arm, year).exists():
            continue
        _cfg, data, scores = n.checked(arm, year=year)
        for role in n.policies(arm):
            labels[arm, role] = scores[role]
            costs.append(cost(name(arm, role), role, data))
    if year:
        season = n.v.search.season
        golds = [
            {
                key: rec[1]
                for key, rec in n.v.search.year.other.categories(
                    season.checked(role)[0]["teacher"]
                ).items()
            }
            for role in ("teacher", "teacher-work")
        ]
        lines = [
            "The transfer check uses another year of offline records with familiar and reworded questions. Both requires success with both phrasings. Paired search also requires both threshold directions. The distractor lies across the threshold and may provide a shortcut.",
            "",
        ]
    else:
        golds = teachers()
        rows = []
        for (arm, role), (hits, doc) in labels.items():
            _, audit = r.prior.decision_audit(doc, hits)
            rows.append(
                row(
                    name(arm, role),
                    *r.stages(golds[1]["search"], audit),
                    len(hits["search"]),
                    len(hits["reading"]),
                )
            )
        lines = [
            "Each action receives 24 tokens. The runner uses 12 lanes, clears prompt memory before every batch and requires identical actions when reversing the request order. All controls here use the same runner. Do not attribute differences from the earlier server counts to an edit. The first four numbers trace searches solved by the 768-token teacher. The last two include all student successes.",
            "",
            "| File and policy | Teacher | Correct start | Then enough evidence | Then solved | Searches /192 | Readings /48 |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            *matched(labels),
            *comparisons(labels, golds),
            *finishing(labels, golds),
        ]
    lines.extend(schedules(labels, golds, year))
    spec = n.config(u.UNION)["switch"] if (u.UNION, n.STATIC) in labels else None
    if spec:
        lines.extend(
            [
                f"The gate specification occupies {len(spec.encode())} bytes as text. The union runner also reserves storage for 40 original blocks, one scratch block and one zero block even in the static control. Its code and runtime libraries are separate from weight bytes.",
                "",
            ]
        )
    return [
        *lines,
        "The first-order costs include prompt processing, generation and gate changes with byte verification, including restoration. They exclude file loading, external tool latency and scoring. Buffers are the reported model, adapter, KV and compute allocations. Gate memory is the extra host payload. Neither figure measures peak process memory.",
        "",
        "| File and policy | Buffers MiB | Gate memory MiB | Switches | Switch ms | Seconds | Generated tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


def broad():
    available = [a for a in panel.ORDER if panel.marker(a).exists()]
    if not available:
        return []
    study = t.h.f.dataset()
    teacher = t.h.f.teacher(study)
    rows, costs = [], []
    for arm in (u.D, *available):
        _, runs, records = (
            t.h.ref.checked(t.s.WIDE, t.b.DUAL, study)
            if arm == u.D
            else panel.checked(arm, study)
        )
        hits, diff, games = r.broad.stable(runs, records, study[0][0])
        if arm == u.D:
            before = hits
        for task, gold in teacher.items():
            rows.append(
                row(arm, task, *r.broad.earlier.overlap(gold, before[task], hits[task]))
            )
        for order in t.p.ORDERS:
            costs.append(
                row(arm, order, diff, games, *r.broad.r.parallel.cost(records[order]))
            )
    return [
        "On the independent reasoning panel all models are static. Compare each to wide Dual within the teacher's successes. Changed paths between orders earn no credit. Reopening Dual checks rollback.",
        "",
        "| File | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "| File | Order | Unstable pairs | Unstable games | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


def report(teachers):
    if not u.DONE.exists():
        return []
    return [
        TITLE,
        "",
        *deployment(),
        *tool_results(teachers),
        *tool_results(teachers, True),
        *broad(),
    ]
