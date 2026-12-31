"""Teacher retention under equal-cost, nonuniform channel removal."""

import dense_joint_budget_trial as trial
import dense_joint_report as bridge
from dense_channel_report import table
from followups import row
from width_study import read

b, j = trial.b, trial.j
START = "**Does protecting the residual stream help at the same file budget?**"


def pairs(results, gold):
    for name in b.WIDTHS:
        if name not in results:
            continue
        for control in (*j.WIDTHS, b.EVEN, b.REVERSE):
            if control not in results or (control in b.WIDTHS and name != b.GUIDED):
                continue
            for skill, solved in results[name].items():
                if skill not in results[control]:
                    continue
                yield row(
                    name,
                    control,
                    skill,
                    len(gold[skill]),
                    len(solved),
                    *bridge.retained(results[control][skill], solved, gold[skill]),
                )


def report():
    if not b.DONE.is_file():
        return []
    d = b.checked()
    t = trial.stage()
    prior = j.checked()
    layouts = []
    for w in (*j.WIDTHS, *b.WIDTHS):
        if w in j.WIDTHS:
            info = prior[j.key(w, j.JOINT)]
            pair = "—"
        else:
            info = d["files"][w]
            pair = f"{d['plans'][w]['diagnostic']['pairs']:.6f}"
        layouts.append(row(w, info["parameters"], info["bytes"], pair))
    lines = [
        START
        + " [Design](ACTIVATIONS.md#can-we-spare-more-by-protecting-the-residual-stream). Parent and Drift use Joint. The other files keep the residual width and the entire final block. Local error measures paired activation changes under a different adapter on the same base. It did not select the layouts.",
        "",
        *table("Layout/Parameters/Bytes/Local error", layouts, 1),
    ]
    done = [w for w in b.WIDTHS if t.tool_marker(w, trial.RELOAD).is_file()]
    if not done:
        return lines
    import dense_report

    gold = dict(dense_report.teacher()[1])
    results, times = {}, []
    study = None
    for w in (*j.WIDTHS, *done):
        ref = w in j.WIDTHS
        stage = bridge.t if ref else t
        if not ref:
            t.tool_checked(w, trial.RELOAD)
        results[w] = stage.tool_checked(w, j.JOINT)
        data = read(stage.tool_marker(w, j.JOINT))["data"]
        times.append(
            row(
                w,
                "tools",
                f"{sum(data['buffers'].values()):.2f}",
                f"{sum(data[k]['seconds'] for k in ('first', 'second')):.2f}",
                "—",
                "yes" if not ref else "reference",
            )
        )
        if not stage.marker(w, j.JOINT).is_file():
            continue
        if study is None:
            bench = trial.d.draw().suite()
            study = bench.dataset()
            qs = study[0][0]
            draws = [
                {q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)
            ]
            gold.update(bridge.old.prior.earlier.split(bench.teacher(study), draws))
        _, runs, docs = stage.runner().checked(w, j.JOINT, study)
        scores, same, _ = bridge.old.audit.result(runs, docs, draws)
        results[w].update(scores)
        for order, doc in docs.items():
            times.append(
                row(
                    w,
                    order,
                    *bridge.old.prior.parallel.cost(doc),
                    "yes" if same else "no",
                )
            )
    return [
        *lines,
        "Only layouts with an exact tool reload are included. Solved covers all cases. The last six columns count teacher successes comparing a reference with the named layout. Reasoning requires success under both request orders.",
        "",
        *table(
            "Layout/Reference/Skill/Teacher/Solved/Before/After/Both/Gained/Lost/Neither",
            list(pairs(results, gold)),
            3,
        ),
        "MiB counts logged buffers. Seconds sum timed calls. Repeat checks reloaded tool trajectories or agreement across reasoning orders.",
        "",
        *table("Layout/Run/MiB/Seconds/Tokens/Repeat", times, 2),
    ]
