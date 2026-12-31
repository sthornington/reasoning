"""Audit physical storage and independently generated trajectories after zero removal."""

import dense_joint_compact_trial as t
import dense_joint_report as bridge
from dense_channel_report import table
from followups import row
from width_study import read

u, j = t.u, t.j
START = "**Can removing padding preserve the recorded decisions?**"


def changes(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("Changed replay conditions")
    return {
        mode: [
            changes(x, y)
            for x, y in zip(
                t.base.s.t.replay(a[mode], mode),
                t.base.s.t.replay(b[mode], mode),
                strict=True,
            )
        ]
        for mode in a
    }


def report():
    if not u.DONE.is_file():
        return []
    import dense_report

    versions = u.checked()
    stage = t.stage()
    costs, exercises, replays = [], [], []
    gold = dict(dense_report.teacher()[1])
    study = None
    for w in u.WIDTHS:
        anchor = t.base.tool_marker(w, j.JOINT)
        original = t.base.tool_checked(w, j.JOINT)
        for label in (j.JOINT, *t.ORDER):
            info = versions[u.key(w, u.PACK if label == u.PACK else u.RESTORE)]
            path = anchor if label == j.JOINT else stage.tool_marker(w, label)
            tests = ["—"] * 3
            if path.is_file():
                scores = original if label == j.JOINT else t.tool_checked(w, label)
                doc = read(path)
                data = doc["data"]
                history = t.base.s.t.replay
                diff = sum(
                    changes(x, y)
                    for x, y in zip(
                        history(read(anchor), "direct"),
                        history(doc, "direct"),
                        strict=True,
                    )
                )
                tests = [
                    f"{sum(data['buffers'].values()):.2f}",
                    f"{sum(data[z]['seconds'] for z in ('first', 'second')):.2f}",
                    diff,
                ]
                for skill, hits in scores.items():
                    exercises.append(
                        row(
                            w,
                            label,
                            skill,
                            len(hits),
                            *bridge.retained(original[skill], hits, gold[skill]),
                        )
                    )
            costs.append(row(w, label, info["parameters"], info["bytes"], *tests))
        if not stage.marker(w, u.PACK).is_file():
            continue
        t.tool_checked(w, u.RESTORE)
        if study is None:
            bench = t.d.draw().suite()
            study = bench.dataset()
            qs = study[0][0]
            draws = [
                {q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)
            ]
            gold.update(bridge.old.prior.earlier.split(bench.teacher(study), draws))
        _, a, first = t.base.runner().checked(w, j.JOINT, study)
        _, b, second = stage.runner().checked(w, u.PACK, study)
        base, stable, _ = bridge.old.audit.result(a, first, draws)
        after, repeated, _ = bridge.old.audit.result(b, second, draws)
        for skill, hits in after.items():
            exercises.append(
                row(
                    w,
                    u.PACK,
                    skill,
                    len(hits),
                    *bridge.retained(base[skill], hits, gold[skill]),
                )
            )
        for mode, diff in compare(first, second).items():
            for label, doc, ok, delta in (
                (j.JOINT, first, stable, [0] * 3),
                (u.PACK, second, repeated, diff),
            ):
                replays.append(
                    row(
                        w,
                        label,
                        mode,
                        *bridge.old.prior.parallel.cost(doc[mode]),
                        "yes" if ok else "no",
                        *delta,
                    )
                )
    return [
        START
        + " [Protocol](ACTIVATIONS.md#can-we-remove-the-empty-directions-without-changing-behavior). Eight stores seven active directions and one zero at the final site. It has exactly the same effective factors after scaling as Joint. Restore reloads Joint. A dash means the tool run is pending. Changed counts differences in recorded search and reading trajectories against Joint on the same base.",
        "",
        *table("Width/Edit/Parameters/Bytes/Tool MiB/Seconds/Changed", costs, 2),
        "Solved counts all correct cases. The remaining columns count only teacher successes relative to Joint. Both means retained on the same case. Neither means lost by both.",
        "",
        *table(
            "Width/Edit/Skill/Solved/Joint/After/Both/Gained/Lost/Neither", exercises, 3
        ),
        *(
            [
                "The final three columns compare question records, game records and per-call outputs against Joint under the same request order. Repeat compares orders for that file. The two orders share examples.",
                "",
                *table(
                    "Width/Edit/Order/MiB/Seconds/Tokens/Repeat/Questions changed/Games changed/Calls changed",
                    replays,
                    3,
                ),
            ]
            if replays
            else []
        ),
    ]
