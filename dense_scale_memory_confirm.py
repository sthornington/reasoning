"""Score two nested memory cuts against the earlier 120B transfer replication."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_entry_confirm as other
import dense_scale_memory_trial as trial
import dense_scale_replay_panel as replay
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

SCRIPT = Path(__file__)
t, c, j, d = trial.t, trial.c, trial.j, trial.d
CUT = "cut"
ARMS = (CUT, *d.ARMS)
TITLE = "**Do the two controls also help on the second transfer draw?**"


def deployment(m):
    if m == CUT:
        return d.d.deployment(m)
    return d.deployment(m)


@cache
def stage():
    old = other.study()
    view = j.d.previous.isolate(replay)
    view.t = old
    view.TAG = "second"
    z = view.build(
        SimpleNamespace(ROOT=d.ROOT, READY=d.READY, ARMS=ARMS, deployment=deployment),
        SCRIPT,
    )
    z.EXTENDED = z.ORDER
    original = z.setup

    def setup(m, mode):
        cfg, width, paths = original(m, mode)
        cfg.update(
            original=read(d.d.READY)["digest"],
            comparison=read(old.student().marker(c.RESET, mode))["digest"],
            teacher=read(old.teacher().marker(t.s.TEST))["digest"],
            first=read(trial.sealed().marker(c.RESET))["digest"],
            protocol=checksum(t.SCRIPT),
        )
        if mode == t.LONG:
            cfg["direct"] = read(z.marker(c.RESET))["digest"]
        return cfg, width, paths

    z.setup = setup
    return z


def jobs(mode):
    from campaign import Work

    if mode not in (t.DIRECT, t.LONG):
        raise ValueError("Unknown budget")
    z = stage()
    old = other.study()
    deps = [
        d.READY,
        d.d.READY,
        trial.sealed().marker(c.RESET),
        old.student().marker(c.RESET, mode),
        old.teacher().marker(t.s.TEST),
    ]
    if mode == t.LONG:
        deps.append(z.marker(c.RESET))
    for m in (*ARMS, c.RESET):
        yield Work(
            "next-memory-second-" + mode + "-" + m,
            z.marker(m, mode),
            (*j.c.d.job().command[:-2], SCRIPT.name, mode, m),
            tuple(deps),
        )
        deps.append(z.marker(m, mode))


def passed(scores, goal):
    def kept(m, k):
        return len(scores[m][1][k] & goal[1][k])

    return all(
        kept(m, k) > kept(b, k)
        for m in ("residual14", "scrambled14")
        for b in ("fit", CUT)
        for k in ("answer", "reversal")
    )


def pairs():
    yield "fit", CUT
    for m in d.ARMS:
        yield "padded", m
        yield "fit", m
        yield CUT, m
    for n in d.study.CUTS:
        for a, b in (
            ("residual", "memory"),
            ("scrambled", "memory"),
            ("residual", "scrambled"),
        ):
            yield a + str(n), b + str(n)


def report():
    z = stage()
    if not z.marker(c.RESET).exists():
        return []
    qs = other.distinct()
    teacher = other.study().teacher().checked(t.s.TEST)["rows"]
    stats, moves, bands, costs, rules = [], [], [], [], []
    for mode in (t.DIRECT, t.LONG):
        if not z.marker(c.RESET, mode).is_file():
            continue
        z.checked(c.RESET, mode)
        docs = {
            "padded": z.checked(t.REF, mode),
            "fit": z.checked(c.BASE, mode),
            **{m: z.checked(m, mode) for m in ARMS},
        }
        if len({doc["tokens"] for doc in docs.values()}) != 1:
            raise ValueError("Inconsistent question tokens")
        for m, doc in docs.items():
            costs.append(
                row(
                    mode,
                    m,
                    sum(x[2] for x in doc["rows"]),
                    sum(not x[3] for x in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        for label, kinds in (
            ("all", t.KINDS),
            ("changed", [k for k in t.KINDS if k != "parcel"]),
        ):
            goal = other.scoring.score(qs, teacher, kinds)
            groups = [sorted({q.group for q in qs if q.kind == k}) for k in kinds]
            results = {
                m: other.scoring.score(qs, doc["rows"], kinds)
                for m, doc in docs.items()
            }
            if label == "all":
                rules.append(
                    mode.title()
                    + (" passed" if passed(results, goal) else " failed")
                    + " the prespecified comparison with both earlier compact files."
                )
            for m, (scores, sets) in results.items():
                stats.append(
                    row(
                        mode,
                        label,
                        m,
                        *scores,
                        len(sets["answer"] & goal[1]["answer"]),
                        len(sets["reversal"] & goal[1]["reversal"]),
                    )
                )
            for a, b in pairs():
                for unit, counts in other.scoring.movements(results, a, b, goal):
                    if unit not in ("answer", "reversal"):
                        continue
                    moves.append(row(mode, label, a, b, unit, *counts))
                    values = other.resample.change(
                        groups, results[a][1][unit], results[b][1][unit], goal[1][unit]
                    )
                    bands.append(
                        row(mode, label, a, b, unit, *other.resample.describe(values))
                    )
    return [
        TITLE
        + " [Replication rule](ACTIVATIONS.md#does-the-advantage-of-the-simpler-rankings-repeat-on-different-questions). The 120B teacher used 768 tokens on a previously generated set of questions from the same families. Direct allows 24 tokens. Reserve allows 768. Cut uses the same retained groups as Fit with the original scales. Changed excludes parcel questions. Kept and Pairs count teacher answers and premise reversals retained. "
        + " ".join(rules),
        "",
        *table(
            "Mode/Panel/File/Asked/Valid/Correct/Right/Wrong/Both/Complete/Kept/Pairs",
            stats,
            3,
        ),
        "Movements on teacher successes.",
        "",
        *table(
            "Mode/Panel/From/To/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            moves,
            5,
        ),
        "Descriptive central 95% ranges from resampling whole groups within each task family.",
        "",
        *table("Mode/Panel/From/To/Unit/Groups/Up/Tie/Down/Net/Low/High", bands, 5),
        "Inference buffers and decoding cost excluding loading.",
        "",
        *table("Mode/File/Tokens/Unfinished/MiB/Seconds", costs, 2),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode, m = sys.argv[1:]
        other.distinct()
        stage().run(m, mode)
