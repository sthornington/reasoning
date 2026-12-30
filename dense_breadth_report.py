"""Compare against matched teacher successes, with paired tools and two request orders."""

import dense_breadth as m
import dense_breadth_control as c
import dense_fresh_report as r
import dense_opening_broad as broad
import dense_quiet_report as tools
from followups import row
from width_study import read

TITLE = "### What did the short deduction training change outside the lesson?"


def overlap(gold, baseline, now):
    return [
        len(now),
        len(gold),
        len(gold & now),
        len(gold - now),
        len((now - baseline) & gold),
        len((baseline - now) & gold),
    ]


def tools_table(teachers):
    orig = m.BASE.checked(m.BASE.key(m.b.K, m.b.DUAL), m.TOOLS)
    catalog = read(tools.pairs.g.h.x.h.SNAPSHOT)
    panels = {k: tools.pairs.keys(k, catalog) for k in tools.pairs.TESTS}

    def augmented(hits):
        return {
            **hits,
            **{
                k + " pairs": tools.pairs.paired(ps, hits[k])
                for k, ps in panels.items()
            },
        }

    base = augmented(orig)
    both = [
        (budget, augmented(g)) for budget, g in zip((24, 768), teachers(), strict=True)
    ]
    rows, failures, cost, scored = [], [], [], {}
    for name in (m.START, *m.ARMS, m.RESET, *c.ARMS, c.RESET):
        control = name in (*c.ARMS, c.RESET)
        if control:
            path = c.dest(name)
        else:
            path = m.original() if name == m.START else m.dest(name, m.TOOLS)
        if not path.exists():
            continue
        if control:
            now = c.checked(name)
        else:
            now = orig if name == m.START else m.tool_results(name)
        data = read(path)["data"]
        cost.append(
            row(
                name,
                f"{sum(data['buffers'].values()):,.2f}",
                f"{sum(data[k]['seconds'] for k in ('first', 'second')):,.2f}",
            )
        )
        if name in (m.RESET, c.RESET):
            continue
        values = augmented(now)
        scored[name] = values
        for budget, gold in both:
            for k, v in values.items():
                rows.append(row(name, budget, k, *overlap(gold[k], base[k], v)))
        failed = (base["search"] - values["search"]) & both[-1][1]["search"]
        stats = tools.pairs.audit.counts(tools.pairs.audit.stages(path, now), failed)
        if stats[-1]:
            raise ValueError("Not a lost search")
        if name != m.START:
            failures.append(row(name, len(failed), sum(stats[:4]), *stats[4:-1]))
    comparison = []
    if c.z.WRONG in scored:
        comparison = [
            "We added the [remaining controls](ACTIVATIONS.md#does-the-transfer-need-a-matched-donor-to-help-search) after seeing the original search counts. Mismatch changes the donor while keeping labels fixed. Solver also changes which labels are included. The table compares the two donor conditions on teacher successes.",
            "",
            "| Teacher budget | Task | Both | Swap only | Mismatch only | Neither |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for budget, gold in both:
            for k in base:
                left, right = (scored[a][k] & gold[k] for a in (c.z.SWAP, c.z.WRONG))
                comparison.append(
                    row(
                        budget,
                        k,
                        len(left & right),
                        len(left - right),
                        len(right - left),
                        len(gold[k] - left - right),
                    )
                )
        comparison.append("")
    return [
        "The archived catalogs have 192 search tasks and 48 readings with evidence supplied. A pair requires both opposing decisions. Students have 24 tokens per action. The reference rows use the 120B teacher at the indicated allowance per action. Gains and losses compare teacher successes on identical tasks against Dual.",
        "",
        "| File | Teacher budget | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Where did the student first lose a search completed by Dual and the deliberating teacher? Opening includes tool, key, premature answer and format errors on the first turn.",
        "",
        "| File | Lost | Opening | Later call | Extra call | Invalid | Citation | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *failures,
        "",
        *comparison,
        "Reset and reopen each require an exact replay of both Dual action logs. Seconds sum inference calls across the two catalogs. Memory sums reported GPU buffers.",
        "",
        "| File | Buffers MiB | Seconds |",
        "|---|---:|---:|",
        *cost,
        "",
    ]


def rescue(teacher, dual, prior, new):
    lost = teacher & (dual - prior)
    return [
        len(lost),
        len(lost & new),
        len((teacher & prior) - new),
        len((teacher & new) - (dual | prior)),
    ]


def panel_table():
    study = m.f.dataset()
    qs = study[0][0]
    draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
    gold = r.earlier.split(m.f.teacher(study), draws)
    scores, rows, cost, orders = {}, [], [], []
    recovery = []
    for name in (m.START, *m.ARMS, *broad.ARMS):
        if name == m.START:
            cfg, runs, docs = m.ref.checked(m.b.K, m.b.DUAL, study)
        elif name in broad.ARMS:
            if not broad.marker(name).exists():
                continue
            cfg, runs, docs = broad.checked(name, study)
        elif m.dest(name, m.PANEL).exists():
            cfg, runs, docs = m.checked(name, study)
        else:
            continue
        a, b = m.p.ORDERS
        delta = r.parallel.compare(runs[a], runs[b], docs[b]["divergence"])
        orders.append(row(name, delta[0], *delta[3:]))
        for mode in m.p.ORDERS:
            count = sum(pair[1][1] == "limit" for pair in runs[mode][1].values())
            cost.append(
                row(
                    name, mode, count, f"{cfg['bytes']:,}", *r.parallel.cost(docs[mode])
                )
            )
        scores[name] = r.earlier.split(
            {k: v & runs[b][0][k] for k, v in runs[a][0].items()}, draws
        )
        for k in r.SKILLS:
            rows.append(
                row(name, k, *overlap(gold[k], scores[m.START][k], scores[name][k]))
            )
            if name in broad.ARMS:
                recovery.append(
                    row(
                        name,
                        k,
                        *rescue(
                            gold[k],
                            scores[m.START][k],
                            scores[m.z.SELF][k],
                            scores[name][k],
                        ),
                    )
                )
    return [
        "This is the earlier six-file panel, now a development comparison. Each model has 768 tokens per turn. Only repeated successes count. Unaided covers two draws of 48 pairs. There are also 16 pairs of supplied readings and 24 games. Each file must preserve all teacher successes previously solved by Dual, with matching paths and outcomes after shuffling.",
        "",
        "For the [opening follow-up](ACTIVATIONS.md#can-a-fixed-start-reverse-the-loss-of-broader-skills), common and alternate force one fixed token at the start of every work field, including each game turn. Self-reset disables this override. All gains and losses below are relative to Dual.",
        "",
        "| File | Skill | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "| File | Changed paths | Changed answers | Changed records | Changed games |",
        "|---|---:|---:|---:|---:|",
        *orders,
        "",
        "Forced counts questions where the work field reached its limit. Seconds and generated tokens include games. All use 3,245,718,528 parameters including the adapter.",
        "",
        "| File | Order | Forced /224 | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
        *cost,
        "",
        *(
            [
                "Among teacher successes, prior loss counts decisions Dual solved and Self lost. Recovered counts that subset solved again. Lost from Self counts newly lost successes relative to Self. New counts successes missed by both originals.",
                "",
                "| File | Skill | Prior loss | Recovered | Lost from Self | New |",
                "|---|---|---:|---:|---:|---:|",
                *recovery,
                "",
            ]
            if recovery
            else []
        ),
    ]


def report(teachers):
    if not m.z.READY.exists():
        return []
    lines = [
        TITLE,
        "",
        "The [broader checks](ACTIVATIONS.md#do-the-shorter-deduction-adapters-preserve-search-and-broader-reasoning) use the saved adapters without any weight edits. Self trained with its own opening and swap used the matched two-clue intervention. Both began at Dual. The catalogs are offline. Live research remains untested here.",
        "",
    ]
    if m.dest(m.ARMS[0], m.TOOLS).exists():
        lines.extend(tools_table(teachers))
    else:
        lines.extend(["The catalog comparison is pending.", ""])
    if m.dest(m.ARMS[0], m.PANEL).exists():
        lines.extend(panel_table())
    return lines
