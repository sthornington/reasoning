"""Separate correct actions on supplied prefixes from completed tool interactions."""

import command_margin as m
import month_progress as mp
import preserve_report as pr
from followups import row
from width_study import read


def commands(sample):
    start = sum(item[2] for item in sample["actions"])
    done = [item[3] for item in sample["actions"]]
    return [
        start,
        sum(done),
        *(sum(done[i::4]) for i in range(4)),
        sum(all(done[i : i + 4]) for i in range(0, 48, 4)),
    ]


def report():
    fits, accuracy, gaps, behavior, costs = [], [], [], [], []
    files = ["teacher"]
    for guide, base in m.SOURCES.items():
        if not m.marker(guide).exists():
            continue
        doc = read(m.marker(guide))
        data = m.verify(guide, doc)
        cfg = doc["config"]
        arms = [base, *m.keys(guide)]
        files.extend(arms)
        for k in arms:
            item = data[k]
            label = m.t.FILES[k]
            if k != base:
                fits.append(
                    row(
                        label,
                        f"{cfg['parameters']:,}",
                        f"{cfg['bytes']:,}",
                        f"{item['changed']:,}",
                        f"{item['history'][-1][0]:.4f}",
                        *[commands(h[1])[1] for h in item["history"]],
                    )
                )
            for j, rec in enumerate(item["physical"]):
                sets = m.p.metrics(rec)[1]
                loss = m.p.losses(data[base]["physical"][j], rec)
                accuracy.append(
                    row(
                        label,
                        ("Fit", "Check")[j],
                        *commands(rec),
                        loss[-1],
                        len(sets[0]),
                        loss[0],
                        len(sets[1]),
                        loss[1],
                    )
                )
            for j, panel in enumerate(item["panels"]):
                values = m.s.summary(panel["own"])
                old = m.s.summary(data[base]["panels"][j]["own"])[2]
                diff = m.s.summary(panel["other"])[2] - old if k != base else None
                gaps.append(
                    row(
                        label,
                        ("Catalog", "New names")[j],
                        *(f"{x:+.3f}" for x in values[:3]),
                        f"{values[2] - old:+.3f}",
                        f"{diff:+.3f}" if diff is not None else "–",
                        *values[3:],
                    )
                )
        a, b = mp.comparisons(base, arms)
        behavior += a
        costs += b
    if not fits:
        return []
    result = [
        "### Can teaching each command token protect complete decisions?",
        "",
        "The [protocol](ACTIVATIONS.md#can-teaching-each-command-token-protect-complete-decisions) requests a one-unit lead over the strongest competing token. Both fits take three steps and decode the rounded scales after each step. First token protects the original margins at later positions. All tokens targets the entire command through termination. RMS is the final fractional scale adjustment before rounding. Each step counts correct commands out of 48 in the fit set.",
        "",
        "| File | Parameters | Bytes | Scales changed | RMS | Step 1 | Step 2 | Step 3 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *fits,
        "",
        "These counts come from reloaded files. Start requires the correct first token. Complete requires every token on supplied prefixes. The four evidence conditions have 12 cases each. All four requires every condition for a given comparison. Reasoning columns use 32 unaided questions with the answer prefix supplied at each position. Lost counts regressions from each starting file.",
        "",
        "| File | Set | Start /48 | Complete /48 | Read | Missing card | No observation | Conflict | All four /12 | Lost commands | Answers /32 | Lost | Pairs /16 | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *accuracy,
        "",
        "Gap subtracts web log odds on sufficient evidence from web log odds on conflicting evidence. Change compares to the starting file. Exchanged moves the activation change to the opposite observation before repeating the comparison. Pairs requires a web opening only on the conflicting side. A non-web token can still be wrong.",
        "",
        "| File | Panel | Conflict | Sufficient | Gap | Change | Exchanged | Web on conflict /24 | Web on sufficient /24 | Pairs /24 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *gaps,
        "",
    ]
    if behavior:
        result += [
            "The independent deployments choose actions freely. Done requires a correct answer and the shortest permitted sequence of calls on 120 searches. The reading control supplies both records. The following tables include finished trials only.",
            "",
            "| Tokens | File | Web | Database | Answer | Invalid | Cutoff | Right | Done | Pairs /60 | Reading /24 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *pr.actions(files),
            "",
            "Gained and lost count changes on the same teacher successes relative to the corresponding starting file. All lost includes tasks missed by the teacher. Unaided comparisons use generated answers.",
            "",
            "| Panel | File | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *behavior,
            "",
            "| Panel | File | Runtime buffers MiB | Total batch seconds |",
            "|---|---|---:|---:|",
            *costs,
            "",
        ]
    return result
