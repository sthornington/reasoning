"""Identify the first failed step and track which teacher successes changed."""

import dense_report as teacher
import dense_route_audit as audit
import dense_scale_context_trial as trial
import dense_scale_offset_report as tools
from dense_channel_report import table
from followups import row

d = trial.d
TITLE = "**Which step failed on the searches that Copy lost?**"


def transition(before, after, target):
    lost = {q for q in target if before[q] == "success" and after[q] != "success"}
    gained = {q for q in target if before[q] != "success" and after[q] == "success"}
    return audit.counts(after, lost)[:-1], audit.counts(before, gained)[:-1]


def states(branch, arms):
    panel = branch.experiment().panel(branch.TOOLS)
    data = tools.tools_for(panel, arms)
    return {m: audit.stages(path, scores) for m, (path, (scores, _)) in data.items()}


def report():
    prev = trial.previous
    if not tools.available(prev.experiment().panel(prev.TOOLS)):
        return []
    target = teacher.teacher()[1]["search"]
    values = states(prev, prev.d.ARMS)
    contrasts = [(d.ZERO, m) for m in prev.d.ARMS[1:]]
    if tools.available(trial.experiment().panel(trial.TOOLS)):
        newer = states(trial, d.ARMS)
        for m in (d.ZERO, d.COPY):
            if newer[m] != values[m]:
                raise ValueError("Search stages changed on reload")
        values.update(newer)
        contrasts.extend((ref, m) for ref in (d.ZERO, d.COPY) for m in d.EDITS)
    first = [row(m, len(target), *audit.counts(v, target)) for m, v in values.items()]
    changes = []
    for ref, m in contrasts:
        lost, gained = transition(values[ref], values[m], target)
        for direction, counts in (("lost", lost), ("gained", gained)):
            changes.append(row(ref, m, direction, sum(counts), *counts))
    keys = "/".join(v.title() for v in audit.CODES[:-1])
    return [
        TITLE,
        "",
        "Each search the local 120B teacher completed receives one outcome. Source and Key describe the first request. Later describes a subsequent request. Verdict means the model reached a final decision and chose incorrectly.",
        "",
        *table("File/Searches/" + keys + "/Success", first, 1),
        "For losses the columns describe where the new file failed. For gains they describe where the old file failed. These are observed failure stages. They do not identify which internal operation caused the change.",
        "",
        *table("From/To/Change/Count/" + keys, changes, 3),
    ]
