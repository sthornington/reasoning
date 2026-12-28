"""Compare layer selection and teacher retention separately on native students."""

import transfer_exchange as t
from followups import row
from width_study import read


def outcomes(trials, target):
    scores = {
        k: t.r.outcome(v["answers"], t.answers.cases(), t.BUDGET)
        for k, v in trials.items()
    }
    intact = scores["intact"][1]
    base = scores["cut"][1]
    for arm, (hits, wins) in scores.items():
        yield [
            arm,
            len(hits),
            len(wins),
            len(wins & intact),
            len(wins & target),
            len(target - wins),
            len(target & (wins - base)),
            len(target & (base - wins)),
            len(wins - target),
        ]


def report():
    scans, comparisons, solved, skills = [], [], [], []
    for role, name in t.tr.LABELS.items():
        if not t.marker(role).exists():
            continue
        measured = t.checked(role)
        panel = measured["repeat"]
        actual = measured["losses"]["selected"]
        setup = read(t.tr.marker(role))["data"]
        depth = t.tr.config(role)["layers"]
        for arm, indices in measured["plans"].items():
            positions = (
                "All" if arm == "full" else ", ".join(map(str, indices)) or "None"
            )
            losses = measured["losses"][arm]
            e = t.x.error(panel, losses)
            scans.append(
                row(
                    name,
                    depth,
                    t.ARMS[arm],
                    positions,
                    f"{setup['narrowed']:,}",
                    f"{e:.5f}",
                )
            )
            if arm == "selected":
                continue
            energy = panel["energy"]
            wins, gain, low, high = t.x.t.contrast((losses, energy), (actual, energy))
            comparisons.append(
                row(
                    name,
                    t.ARMS[arm],
                    wins,
                    f"{gain:+.5f}",
                    f"{low:+.5f} to {high:+.5f}",
                )
            )
        if not t.marker(role, "generation").exists():
            continue
        trials = t.checked(role, "generation")
        target = {i for i, win in enumerate(t.answers.checked("teacher")[1]) if win}
        baseline = t.r.outcome(trials["cut"]["answers"], t.answers.cases(), t.BUDGET)[1]
        for arm, *counts in outcomes(trials, target):
            rec = trials[arm]
            solved.append(
                row(
                    name,
                    t.ARMS[arm],
                    *counts,
                    f"{rec['parameters']:,}",
                    f"{rec['peak'] / 2**30:.2f}",
                    f"{rec['answers']['seconds']:.1f}",
                )
            )
            wins = t.r.outcome(rec["answers"], t.answers.cases(), t.BUDGET)[1]
            for skill in t.tr.bal.s.lessons.KINDS:
                group = {
                    i for i, q in enumerate(t.answers.cases()[::2]) if q.domain == skill
                }
                goals = group & target
                skills.append(
                    row(
                        name,
                        t.ARMS[arm],
                        skill,
                        len(goals),
                        len(wins & group),
                        len(goals & wins),
                        len(goals - wins),
                        len(goals & (baseline - wins)),
                    )
                )
    if not scans:
        return []
    out = [
        "### Does the activation exchange rule transfer to separately trained students?",
        "",
        "The [transfer experiment](ACTIVATIONS.md#does-the-activation-exchange-rule-transfer-to-separately-trained-students) independently removes one quarter of every feed-forward layer in each BF16 checkpoint. Layers are counted from zero. A selection always chooses one projection per depth range. We hold the channels fixed for all edits within a model. These are in-memory parameter counts. No file reduction has been measured here.",
        "",
        "E compares the change in the final normalized prompt state with the intact checkpoint on 32 replication pairs. Lower is better. Each checkpoint has its own reference. Selection used a separate 16 pairs.",
        "",
        "| Checkpoint | Depth | Method | Layers refitted | Parameters | E |",
        "|---|---:|---|---|---:|---:|",
        *scans,
        "",
        "Positive reductions favor the exchange rule. The interval is descriptive and comes from 2,000 paired resamples within each skill and difficulty. The checkpoints share these questions.",
        "",
        "| Checkpoint | Comparator | Improved /32 | Error reduction | 95% interval |",
        "|---|---|---:|---:|---:|",
        *comparisons,
        "",
    ]
    if solved:
        out += [
            "Native generation allows each question 768 tokens. Original kept counts matches with the same unedited checkpoint. Teacher kept and Missed use the 120B successes. Gained and Lost compare matches with the teacher against the cut within the same checkpoint, including the intact row. Other counts successes on teacher misses. Identical edits share one generation. Peak allocator use includes the experiment's resident calibration and repair tensors.",
            "",
            "| Model | Method | Singles /64 | Pairs /32 | Original kept | Teacher kept | Missed | Gained | Lost | Other | Parameters | Peak GiB | Seconds |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *solved,
            "",
            "| Model | Method | Skill | Teacher /8 | Solved /8 | Teacher kept | Missed | Lost |",
            "|---|---|---|---:|---:|---:|---:|---:|",
            *skills,
            "",
        ]
    return out
