"""Measure the separate effects of channel selection and packing at fixed size."""

from statistics import mean

import dense_scale_entry_report as entry
import dense_scale_sixteen_opening as opening
import dense_scale_sixteen_order_trial as extra
from dense_channel_report import table
from followups import row

base = extra.original
t, c = base.t, base.c
START = "**Do smaller channel groups protect reasoning at the same physical size?**"
LAYOUTS = {
    "diagonal": ("individual", "rank"),
    "active-source": ("individual", "source"),
    "active-shuffle": ("individual", "shuffle"),
    "sorted": ("joint", "rank"),
    "source": ("joint", "source"),
    "shuffle": ("joint", "shuffle"),
}


def contrasts(items):
    """Vary one factor at a time, plus each comparison to the original cut."""
    for m in LAYOUTS:
        if m in items:
            yield "fit", m
    for a, b in (
        ("sorted", "diagonal"),
        ("source", "active-source"),
        ("shuffle", "active-shuffle"),
        ("source", "sorted"),
        ("shuffle", "sorted"),
        ("shuffle", "source"),
        ("active-source", "diagonal"),
        ("active-shuffle", "diagonal"),
        ("active-shuffle", "active-source"),
    ):
        if a in items and b in items:
            yield a, b


def summary(data, ref):
    cols = list(zip(*data, strict=True))
    if len(cols) != 4 or len(data) != len(ref):
        raise ValueError("Mismatched measurements")
    return [
        *(f"{mean(v):.6f}" for v in cols),
        f"{mean(map(mean, data)):.6f}",
        *(sum(x[i] < y[i] for x, y in zip(data, ref, strict=True)) for i in range(4)),
    ]


def local():
    coarse = [r[1] for r in base.d.f.tested()]
    held = {"fit": coarse}
    costs, rows, train, layer = [], [], [], []
    for driver in (base, extra):
        d = driver.d
        if not d.READY.is_file() or not d.fit.HELD.is_file():
            continue
        if driver is extra:
            extra.order.aligned()
        pack = d.checked(verify=True)
        fitted = d.fit.checked(verify=True)
        test = d.fit.tested()
        for m in d.ARMS:
            ref = pack["refs"][m]
            costs.append(
                row(m, *LAYOUTS[m], ref["parameters"], ref["bytes"], pack["changed"][m])
            )
            held[m] = [x[m] for x in test]
            arm = [x["arms"][m] for x in fitted]
            train.append(
                row(
                    m,
                    *(
                        f"{mean(mean(v[key]) for v in arm):.6f}"
                        for key in ("before", "after")
                    ),
                )
            )
    for m, data in held.items():
        rows.append(row(m, *summary(data, coarse)))
        for k, vals in enumerate(data):
            layer.append(row(m, k, *(f"{v:.6f}" for v in vals)))
    diff = [
        row(a, b, *summary(held[b], held[a])[-4:])
        for a, b in contrasts(held)
        if a != "fit"
    ]
    return [
        START
        + " [Selection protocol](ACTIVATIONS.md#can-sorting-sixteen-channel-groups-protect-more-reasoning-at-the-same-physical-size) and [extra order controls](ACTIVATIONS.md#does-packing-order-matter-when-we-keep-the-individually-strongest-groups). Each layer keeps 304 groups of sixteen. Individual ranks groups by their own contributions. Joint estimates which contributions can cancel. Rank packs the chosen groups by descending individual contribution. The layout changes which groups share a rounded multiplier. Adjusted counts multipliers changed by the final fit.",
        "",
        *table("File/Selection/Order/Parameters/Bytes/Adjusted", costs, 3),
        "Mean training error before and after refitting shared multipliers. The selection used a projection onto 64 random signs. All errors use the full output coordinates.",
        "",
        *table("File/Before/After", train, 1),
        "Relative squared error on held inputs from the uncut 2.98B student. Q measures question responses and E evidence responses. Change measures the difference between paired inputs. Mean weights each view and each of 23 layers equally. The last four columns count layers with lower error than Fit, which kept groups of 256. These tests reuse the original input at each layer and exclude propagation of upstream errors.",
        "",
        *table(
            "File/Q/Q change/E/E change/Mean/Better Q/Better Q change/Better E/Better E change",
            rows,
            1,
        ),
        "Layers where To reduced held error relative to From, keeping either selection or order fixed.",
        "",
        *table("From/To/Q/Q change/E/E change", diff, 2),
        "Held errors by layer.",
        "",
        *table("File/Layer/Q/Q change/E/E change", layer, 1),
    ]


def grouped(groups, before, after, teacher):
    """Keep the correlated variants together when checking sensitivity to a single group."""
    delta = dict.fromkeys(groups, 0)
    for sign, keys in ((-1, before), (1, after)):
        for key in keys & teacher:
            delta[key[0]] += sign
    values = list(delta.values())
    net = sum(values)
    return (
        len(values),
        sum(v > 0 for v in values),
        sum(v < 0 for v in values),
        values.count(0),
        net,
        net - max(values),
        net - min(values),
    )


def decisions(drivers=(base, extra), compare=contrasts):
    scores, moves, costs, losses = [], [], [], []
    groups = []
    for name, mode in (
        (base.TAG, t.DIRECT),
        (base.TAG, t.LONG),
        (base.FIRST, t.DIRECT),
        (base.SECOND, t.DIRECT),
    ):
        edits = {}
        for driver in drivers:
            stage = (
                driver.sealed()
                if name == base.TAG
                else driver.experiment().panel(name).stage()
            )
            if not stage.marker(c.RESET, mode).is_file():
                continue
            stage.checked(c.RESET, mode)
            edits.update({m: stage.checked(m, mode) for m in driver.d.ARMS})
        if not edits:
            continue
        qs, old = entry.ledger.early.load_panel(name)
        teacher = entry.ledger.teacher(name)
        gold = teacher.checked(t.s.TEST)["rows"]
        if any(
            (q.uid, q.prompt, q.answer) != (p.uid, p.prompt, p.answer)
            for q, p in zip(qs, teacher.s.study()[t.s.TEST], strict=True)
        ):
            raise ValueError("Changed teacher questions")
        if mode == t.DIRECT:
            docs = {"padded": entry.ledger.reference(name), "fit": old["fit"], **edits}
        else:
            docs = {
                "padded": t.student().checked(t.REF, mode),
                "fit": t.student().checked(c.BASE, mode),
                **edits,
            }
        if len({doc["tokens"] for doc in docs.values()}) != 1:
            raise ValueError("Changed input tokenization")
        for a, b in compare(docs):
            changes = entry.losses(qs, gold, docs[a]["rows"], docs[b]["rows"])
            losses.append(row(name, mode, a, b, *changes))
        for m, doc in docs.items():
            costs.append(
                row(
                    name,
                    mode,
                    m,
                    sum(v[2] for v in doc["rows"]),
                    sum(not v[3] for v in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        families = {"all": {q.kind for q in qs}}
        if name == base.TAG:
            families.update({k: [k] for k in t.KINDS})
        for label, kinds in families.items():
            goal = entry.r.score(qs, gold, kinds)
            rec = {m: entry.r.score(qs, doc["rows"], kinds) for m, doc in docs.items()}
            for m, (stats, sets) in rec.items():
                scores.append(
                    row(
                        name,
                        mode,
                        label,
                        m,
                        *stats,
                        *(len(sets[k] & goal[1][k]) for k in ("answer", "reversal")),
                    )
                )
            for a, b in compare(rec):
                if label == "all":
                    for measure in ("answer", "reversal"):
                        counts = grouped(
                            {q.group for q in qs},
                            rec[a][1][measure],
                            rec[b][1][measure],
                            goal[1][measure],
                        )
                        groups.append(row(name, mode, a, b, measure, *counts))
                for unit, stats in entry.r.movements(rec, a, b, goal):
                    if unit in ("answer", "reversal"):
                        moves.append(row(name, mode, label, a, b, unit, *stats))
    if not scores:
        return []
    return [
        "Independent generation with 24 tokens in Direct and 768 in Reserve. Padded is the uncut student. Fit is the previous compact model. Right and Wrong count premise reversals. Both requires both instructions and Complete requires all twelve answers in a group. Kept and Pairs count answers and reversals also solved by the 120B teacher.",
        "",
        *table(
            "Panel/Mode/Family/File/Asked/Valid/Correct/Right/Wrong/Both/Complete/Kept/Pairs",
            scores,
            4,
        ),
        "Paired changes on the teacher’s successes. Gained and Lost count cases that differ between the two files.",
        "",
        *table(
            "Panel/Mode/Family/From/To/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            moves,
            6,
        ),
        "Each group has twelve related variants. Up, Down and Tied compare the number of teacher successes kept in each group. Net counts the overall change. Low and High give the range of net changes when omitting one entire group at a time. These bounds describe sensitivity to one group and carry no confidence level.",
        "",
        *table("Panel/Mode/From/To/Unit/Groups/Up/Down/Tied/Net/Low/High", groups, 5),
        "What happened to answers lost on questions solved by the teacher? Wrong counts valid but incorrect choices. Invalid counts completed replies outside the allowed options. Timeout means the reply failed to finish within budget.",
        "",
        *table(
            "Panel/Mode/From/To/Teacher/Before/After/Gained/Lost/Wrong/Invalid/Timeout",
            losses,
            4,
        ),
        "Measured inference buffers and decoding times excluding loading.",
        "",
        *table("Panel/Mode/File/Tokens/Unfinished/MiB/Seconds", costs, 3),
    ]


def autonomous(drivers=(base, extra), compare=contrasts):
    tools = entry.tools
    edits = {}
    for driver in drivers:
        panel = driver.experiment().panel(base.TOOLS)
        if tools.available(panel):
            edits.update(tools.tools_for(panel, driver.d.ARMS))
    if not edits:
        return []
    prior = tools.refs()
    docs = {"padded": prior["padded"], "fit": prior["fit"], **edits}
    goal = entry.dense_report.teacher()[1]
    moves, costs = [], []
    for a, b in compare(docs):
        for task in ("search", "reading"):
            moves.append(
                row(
                    a,
                    b,
                    task,
                    len(goal[task]),
                    *entry.retained(
                        docs[a][1][0][task], docs[b][1][0][task], goal[task]
                    ),
                )
            )
    for m, (_, (_, rec)) in docs.items():
        raw = rec["data"]
        costs.append(
            row(
                m,
                f"{sum(raw['buffers'].values()):.2f}",
                f"{sum(raw[k]['seconds'] for k in ('first', 'second')):.2f}",
            )
        )
    return [
        "Right request counts correct first calls on the 188 searches solved by the teacher. Search requires finishing successfully. The final five columns cover 48 supplied readings.",
        "",
        *tools.action_rows(docs),
        "Paired changes on the teacher’s search and reading successes.",
        "",
        *table(
            "From/To/Task/Teacher/Before/After/Shared/Gained/Lost/Neither", moves, 3
        ),
        "Inference buffers and combined decoding times.",
        "",
        *table("File/MiB/Seconds", costs, 1),
    ]


def report():
    if not base.d.READY.is_file() or not base.d.fit.HELD.is_file():
        return []
    return [*local(), *decisions(), *autonomous(), *opening.report()]
