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


def pair_truth(first, second, left, right):
    """Condition on correctness, a changed name and preference for maximum counts."""
    from itertools import permutations

    people, p, x = first
    names, q, y = second
    if names != people or [v for _, v in x] != [v for _, v in y]:
        raise ValueError("Unmatched logic")
    [j] = [i for i in range(4) if x[i] != y[i]]

    def satisfied(side, k):
        neg, group = side[j]
        return (people[k] in group) != neg

    def pattern(a, b):
        return (satisfied(x, a), satisfied(y, b))

    gold = pattern(p.index(1), q.index(1))
    if min(left, right) < 0 or left == right:
        return gold, None, 0.0

    def signature(a, b):
        return (p[a] == 1, q[b] == 1, p[a] == max(p), q[b] == max(q))

    options = [
        all(pattern(a, b))
        for a, b in permutations(range(4), 2)
        if signature(a, b) == signature(left, right)
    ]
    return gold, pattern(left, right), sum(options) / len(options)


def changed_clues(name, gold, runs, questions):
    import dense_logic_time as puzzle

    pairs = {}
    for q in questions:
        pair = q.uid.rsplit("-", 1)[0]
        if pair in gold["logic"]:
            pairs.setdefault(pair, []).append(q)
    if len(pairs) != len(gold["logic"]):
        raise ValueError("Missing logic pair")

    def index(q):
        a, b = (runs[k][1][q.uid][0] for k in draw.earlier.p.ORDERS)
        if not a["done"] or not b["done"]:
            return -1
        i = puzzle.choice(q, a["pred"])
        return i if puzzle.choice(q, b["pred"]) == i else -1

    switch = correct = wrong = needed = solved = 0
    expected = 0.0
    for a, b in pairs.values():
        want, choice, baseline = pair_truth(
            puzzle.parse(a), puzzle.parse(b), index(a), index(b)
        )
        expected += baseline
        switch += choice is not None
        correct += choice == (True, True)
        wrong += choice == (False, False)
        needed += not any(want)
        solved += not any(want) and choice == (False, False)
    return row(
        name, len(pairs), switch, correct, wrong, f"{expected:.2f}", needed, solved
    )


def overlap(scores, gold):
    candidates = [k for k in scores if k[0] != files.WIDE and k[1] == files.JOINT]
    if len(candidates) != 2:
        return []
    a, b = candidates
    return [
        "How much do the two narrowed Joint files agree on the teacher's successes? Both counts the same solved pair or game. Either is an upper bound with perfect per-case selection.",
        "",
        f"| Skill | Teacher | {a[0]} only | {b[0]} only | Both | Either | Neither |",
        "|---|" + "---:|" * 6,
        *(
            row(
                s,
                len(ref),
                len(i - j),
                len(j - i),
                len(i & j),
                len(i | j),
                len(ref - i - j),
            )
            for s, ref in gold.items()
            for i, j in [(ref & scores[a][s], ref & scores[b][s])]
        ),
        "",
    ]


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
    categories, logic, polarity = [], [], []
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
        polarity.append(changed_clues(name, gold, runs, study[0][0]))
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
        "",
        "In each teacher-solved logic pair, one statement changes polarity. Switch counts a different valid name for each member stable across request orders. True and False count pairs in which the chosen names make that statement true twice or false twice. The expected true count samples distinct names uniformly subject to the same correct or wrong status and the same maximum-count status on each side. Match counts the false-twice pattern when required. Matching that pattern alone can still give a wrong name.",
        "",
        "| File | Pairs | Switch | True | False | Expected true | Need false | Match |",
        "|---|" + "---:|" * 7,
        *polarity,
        "",
        *overlap(scores, gold),
    ]
