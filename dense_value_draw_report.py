"""Audit broad transfer by task, draw, parent and teacher success set."""

import dense_fresh_report as prior
import dense_value_draw as draw
from followups import row
from width_study import read

files = draw.files
START = "**How much reasoning survives both the width cut and the value edit?**"
SKILLS = prior.SKILLS


def parent(key):
    k, arm = key
    if key == (files.WIDE, files.JOINT):
        return None
    if arm == files.JOINT:
        return files.WIDE, files.JOINT
    return k, {files.PRODUCT: files.JOINT, files.COMBINED: files.PRODUCT}[arm]


def changes(gold, old, new):
    return [
        len(old),
        len(new),
        len(new - old),
        len(old - new),
        len(gold),
        len(gold & new),
        len(gold - new),
        len(new - gold),
        len((new - old) & gold),
        len((old - new) & gold),
    ]


def passes(gold, old, new, stable):
    return (
        stable
        and all(not old[s] - new[s] for s in SKILLS)
        and all(
            len(new[s] & gold[s]) > len(old[s] & gold[s]) for s in ("draw 1", "draw 2")
        )
    )


def result(runs, docs, draws):
    first, changed = draw.earlier.p.ORDERS
    gaps = prior.parallel.compare(
        runs[first], runs[changed], docs[changed]["divergence"]
    )
    stable = not any((gaps[0], *gaps[3:]))
    joint = {s: runs[first][0][s] & runs[changed][0][s] for s in runs[first][0]}
    return prior.earlier.split(joint, draws), stable, (gaps[0], *gaps[3:])


def report():
    if not draw.INPUTS.is_file():
        return []
    suite = draw.suite()
    study = suite.dataset()
    out = [
        START
        + " [Seven deployments fixed before two new draws](ACTIVATIONS.md#do-the-improved-citations-preserve-tool-use-and-broad-reasoning). Count complete question pairs or successful games. The teacher controls its own stopping within 768 tokens. Each student has the same ceiling with a reserved final answer. Both student request orders must succeed. Evidence is supplied here. Autonomous search is scored separately.",
        "",
    ]
    if not draw.TEACHER.is_file():
        return [
            *out,
            "The 224 questions and 24 games are registered. The teacher comparison is pending.",
            "",
        ]
    draws = [
        {q.uid.rsplit("-", 1)[0] for q in study[0][0][i : i + 112]} for i in (0, 112)
    ]
    gold = prior.earlier.split(suite.teacher(study), draws)
    teacher = read(draw.TEACHER)
    t_time = sum(v[0] for v in teacher["calls"])
    t_tokens = sum(n for _, batch in teacher["calls"] for n, _ in batch)
    out.extend(
        [
            f"The teacher generated {t_tokens:,} tokens in {t_time:.2f} seconds across the questions and game turns.",
            "",
            "| Skill | Trials | 120B solved |",
            "|---|---:|---:|",
            *(
                row(s, n, len(gold[s]))
                for s, n in zip(SKILLS, prior.LIMITS, strict=True)
            ),
            "",
        ]
    )
    categories, logic = [], []
    scores = {}
    changes_table = []
    checks = []
    costs = []
    stable = {}
    for key in files.FILES:
        if not draw.marker(*key).is_file():
            continue
        cfg, runs, docs = draw.runner().checked(*key, study)
        new, stable[key], gaps = result(runs, docs, draws)
        scores[key] = new
        ancestor = parent(key)
        old = scores.get(ancestor)
        name = "/".join(key)
        categories.extend(
            prior.outcomes.entries(name, gold, runs, study[0][0], draw.earlier.p.ORDERS)
        )
        logic.append(
            prior.outcomes.logic(name, gold, runs, study[0][0], draw.earlier.p.ORDERS)
        )
        label = "/".join(ancestor) if ancestor else "—"
        verdict = "—"
        if old is not None:
            verdict = (
                "yes"
                if passes(gold, old, new, stable[key] and stable[ancestor])
                else "no"
            )
        elif ancestor:
            verdict = "pending"
        checks.append(row(name, *gaps, "yes" if stable[key] else "no", verdict))
        for s in SKILLS:
            if old is None:
                v = changes(gold[s], set(), new[s])
                values = ["—", v[1], "—", "—", *v[4:8], "—", "—"]
            else:
                values = changes(gold[s], old[s], new[s])
            changes_table.append(row(name, label, s, *values))
        costs.extend(
            row(name, mode, cfg["parameters"], cfg["bytes"], *prior.parallel.cost(doc))
            for mode, doc in docs.items()
        )
    if not scores:
        return out
    return [
        *out,
        "Joint at 2.63B is compared with Wide at 3.25B. Product is compared with Joint at its own width. Combined is compared with Product. Extra counts questions or games the teacher missed. The last two columns restrict gains and losses to teacher successes.",
        "",
        "| File | Parent | Skill | Old | New | Gain | Loss | Teacher | Kept | Missed | Extra | Gained of teacher | Lost of teacher |",
        "|---|---|---|" + "---:|" * 10,
        *changes_table,
        "",
        "Order checks compare token sequences, normalized answers, full question records and games. A positive test requires stable files, zero losses against the parent in every skill, and more teacher successes on each unaided draw.",
        "",
        "| File | Token changes | Answer changes | Questions changed | Games changed | Stable | Positive |",
        "|---|---:|---:|---:|---:|---|---|",
        *checks,
        "",
        "Buffers combine reported model, adapter, KV and compute allocations. Seconds and tokens cover both draws and all game turns in each order.",
        "",
        "| File | Order | Parameters | Bytes | MiB | Seconds | Tokens |",
        "|---|---|" + "---:|" * 5,
        *costs,
        "",
        *prior.outcomes.table(categories),
        *prior.outcomes.logic_table(logic),
    ]
