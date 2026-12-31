"""Separate local trajectory reconstruction from autonomous choices on real files."""

from types import SimpleNamespace

import dense_scale_entry_report as entry
import dense_scale_path_trial as trial
from dense_channel_report import table
from followups import row

d, tr, t, c = trial.d, trial.d.tr, trial.t, trial.c
START = "**Can later work states be restored while keeping the opening edit fixed?**"


def autonomous():
    # Use the original action scorer with this panel's distinct files and focal edit.
    view = trial.j.d.previous.isolate(entry)
    view.trial = trial
    view.d = SimpleNamespace(ARMS=d.ARMS, MEAN=d.MATCH)
    return view.autonomous()


def comparisons():
    z = trial.sealed()
    decisions, moves, costs = [], [], []
    if not z.marker(c.RESET).is_file():
        return []
    qs = t.panel().study()[t.s.TEST]
    teacher = t.teacher().checked(t.s.TEST)["rows"]
    for mode in (t.DIRECT, t.LONG):
        if not z.marker(c.RESET, mode).is_file():
            continue
        z.checked(c.RESET, mode)
        docs = {m: z.checked(m, mode) for m in (t.REF, c.BASE, *d.ARMS)}
        if len({doc["tokens"] for doc in docs.values()}) != 1:
            raise ValueError("Different tokenization")
        for m, doc in docs.items():
            costs.append(
                row(
                    mode,
                    m,
                    sum(v[2] for v in doc["rows"]),
                    sum(not v[3] for v in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        for label, kinds in [("all", t.KINDS), *((k, [k]) for k in t.KINDS)]:
            goal = entry.r.score(qs, teacher, kinds)
            all_scores = {
                m: entry.r.score(qs, doc["rows"], kinds) for m, doc in docs.items()
            }
            for m, (scores, sets) in all_scores.items():
                counts = [len(sets[k] & goal[1][k]) for k in ("answer", "reversal")]
                decisions.append(row(mode, label, m, *scores, *counts))
                if m != d.MATCH:
                    for unit, stats in entry.r.movements(all_scores, m, d.MATCH, goal):
                        if unit in ("answer", "reversal"):
                            moves.append(row(mode, label, m, unit, *stats))
    return [
        "Independent decisions with 24 tokens for direct answers and 768 for reserve. Padded is the uncut student and Eight the unchanged cut. Right and Wrong count premise reversals. Both requires both instructions, Complete all twelve variations. Kept and Pairs count answers and reversals also solved by the 120B teacher.",
        "",
        *table(
            "Mode/Family/File/Asked/Valid/Correct/Right/Wrong/Both/Complete/Kept/Pairs",
            decisions,
            3,
        ),
        "Changes to Matched on the teacher’s successes.",
        "",
        *table(
            "Mode/Family/From/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            moves,
            4,
        ),
        "Generation cost excluding load. MiB counts reported inference buffers.",
        "",
        *table("Mode/File/Tokens/Unfinished/MiB/Seconds", costs, 2),
    ]


def report():
    if not d.READY.is_file():
        return []
    tr.checked(verify=True)
    doc = d.checked(verify=True)
    scores, files = [], []
    for m in d.ARMS:
        r = doc["refs"][m]
        effects = doc["effects"][m]
        files.append(row(m, r["parameters"], r["bytes"], f"{effects['leak']:.8f}"))
        for split in d.SPLITS:
            for k, (count, err, pair) in zip(tr.LENGTHS, effects[split], strict=True):
                scores.append(row(split, m, k, count, f"{err:.6f}", f"{pair:.6f}"))
    return [
        START
        + " [Design](ACTIVATIONS.md#can-the-compact-model-maintain-a-line-of-reasoning-after-it-starts). Start contains only the prior work intervention. Common adds a mean residual correction by position, Matched uses the actual uncut state and Swap uses the opposite premise with an identical history. Leak measures the added signal on protected training positions, relative to the average squared gap between widths.",
        "",
        *table("File/Parameters/Bytes/Leak", files, 1),
        "Step counts work tokens supplied before the measurement. Error is the fraction of squared residual difference remaining at layer 22 on fixed inputs. Contrast measures the same fraction after differencing the two sides of each premise pair. Values below one mean closer to the uncut 2.98B student. These estimates exclude propagation through earlier tokens.",
        "",
        *table("Split/File/Step/Count/Error/Contrast", scores, 2),
        *trial.probe.report(),
        *comparisons(),
        *autonomous(),
    ]
