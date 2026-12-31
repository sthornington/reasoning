"""Report verified single-model interventions with matched decisions and costs."""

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
