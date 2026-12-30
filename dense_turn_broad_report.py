"""Count whole search trajectories and matched decisions after rotating block 25."""

import dense_breadth_report as earlier
import dense_turn_broad as trial
from followups import row
from width_study import read

h, m, p, b = trial.h, trial.m, trial.p, trial.b
r, pairs = earlier.r, earlier.tools.pairs
TITLE = "### Did the rotated direction preserve complete actions and games?"


def different(base, actual):
    count = 0
    size = 0
    for left, right in zip(base, actual, strict=True):
        for a, c in zip(left, right, strict=True):
            if a["uid"] != c["uid"]:
                raise ValueError("Different catalog order")
            size += 1
            count += a["actions"] != c["actions"]
    if size != 240:
        raise ValueError("Missing actions")
    return count


def tool_table(teachers):
    panels = {k: pairs.keys(k, read(pairs.g.h.x.h.SNAPSHOT)) for k in pairs.TESTS}

    def score(hits):
        return {
            **hits,
            **{
                k + " pairs": pairs.paired(group, hits[k])
                for k, group in panels.items()
            },
        }

    basefile = h.dest(h.z.SELF, h.TOOLS)
    base = score(h.tool_results(h.z.SELF))
    calls = h.v.t.replay(read(basefile), "direct")
    rows = []
    costs = []
    gold = [score(v) for v in teachers()]
    for arm in (h.z.SELF, *m.ARMS, trial.RESET):
        if arm == h.z.SELF:
            path = basefile
            hits = base
        else:
            path = trial.path(arm, h.TOOLS)
            if not path.exists():
                continue
            hits = score(trial.tool_results(arm))
        doc = read(path)
        data = doc["data"]
        changes = different(calls, h.v.t.replay(doc, "direct"))
        elapsed = sum(data[k]["seconds"] for k in ("first", "second"))
        costs.append(
            row(arm, changes, f"{sum(data['buffers'].values()):,.2f}", f"{elapsed:.2f}")
        )
        if arm == trial.RESET:
            continue
        for limit, target in zip((24, 768), gold, strict=True):
            for k, v in hits.items():
                rows.append(row(arm, limit, k, *earlier.overlap(target[k], base[k], v)))
    return [
        "Both offline catalogs use 24 tokens per student action. Each trajectory is a complete list of actions for one of the 192 searches or 48 readings. Reset must exactly repeat the two original logs. An opposite-decision pair requires both tasks to succeed. Gains and losses refer to teacher successes relative to Self.",
        "",
        "| File | Changed trajectories /240 | Buffers MiB | Seconds |",
        "|---|---:|---:|---:|",
        *costs,
        "",
        "| File | Teacher allowance | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def stable(runs, docs, qs):
    a, c = p.ORDERS
    old, new = runs[a], runs[c]
    changes = docs[c]["divergence"]
    exclude = {q.uid.rsplit("-", 1)[0] for q, n in zip(qs, changes, strict=True) if n}
    games = {k for k, v in old[2].items() if v != new[2][k]}
    scores = {
        k: (v & new[0][k]) - (games if k == "games" else exclude)
        for k, v in old[0].items()
    }
    return scores, len(exclude), len(games)


def panel():
    study = h.f.dataset()
    questions = study[0][0]
    draws = [
        {q.uid.rsplit("-", 1)[0] for q in questions[i : i + 112]} for i in (0, 112)
    ]
    gold = r.earlier.split(h.f.teacher(study), draws)
    base = None
    rows, costs = [], []
    for arm in (h.z.SELF, h.z.START, *m.ARMS):
        if arm == h.z.SELF:
            cfg, runs, docs = h.checked(arm, study)
        elif arm == h.z.START:
            cfg, runs, docs = h.ref.checked(b.K, b.DUAL, study)
        elif trial.path(arm, trial.PANEL).exists():
            cfg, runs, docs = trial.checked(arm, study)
        else:
            continue
        scores, changed, games = stable(runs, docs, questions)
        values = r.earlier.split(scores, draws)
        if base is None:
            base = values
        for k in r.SKILLS:
            rows.append(row(arm, k, *earlier.overlap(gold[k], base[k], values[k])))
        for mode in p.ORDERS:
            costs.append(
                row(
                    arm,
                    mode,
                    changed,
                    games,
                    f"{cfg['bytes']:,}",
                    *r.parallel.cost(docs[mode]),
                )
            )
    return [
        "The broader test has 224 questions in pairs and 24 interactive games. Reordering must reproduce the question paths and the recorded game actions. Changes give the number of excluded pairs or games. All weights have 3,245,718,528 parameters including the adapter. Gains and losses compare against Self on the same teacher successes.",
        "",
        "| File | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "| File | Order | Changed pairs | Changed games | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


def report(teachers):
    if not trial.native.first_file(m).exists():
        return []
    parts = [
        TITLE,
        "",
        "The [broader test](ACTIVATIONS.md#does-the-rotated-direction-preserve-complete-tool-use-and-play) evaluates the exported adapters through the original search and reasoning controllers. The earlier next-token checks used fixed histories. Here each file generates its own actions. The two catalogs and question draws have been used before.",
        "",
    ]
    if trial.path(m.NEW, trial.TOOLS).exists():
        parts.extend(tool_table(teachers))
    else:
        parts.extend(["The full catalog runs are pending.", ""])
    if trial.path(m.NEW, trial.PANEL).exists():
        parts.extend(panel())
    return parts
