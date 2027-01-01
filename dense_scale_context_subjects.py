"""Resample entire evidence subjects within each catalog, preserving all its conditions."""

import dense_scale_context_losses as losses
import dense_scale_entry_groups as groups
from dense_channel_report import table
from followups import row

t = losses.trial
TITLE = "**How widely did the change in autonomous searches transfer across subjects?**"


def by_subject(goal, before, after):
    catalog = {}
    for label, (subject, _, _) in goal:
        family = catalog.setdefault(label, {})
        family.setdefault(subject, 0)
    for item in goal:
        label, (subject, _, _) = item
        catalog[label][subject] += int(item in after) - int(item in before)
    if (
        len(catalog) != 2
        or len({k for g in catalog.values() for k in g}) != 24
        or any(len(g) != 12 for g in catalog.values())
    ):
        raise ValueError("Expected two separate twelve-subject catalogs")
    blocks = [list(catalog[k].values()) for k in sorted(catalog)]
    result = groups.describe(blocks)
    if result[4] != len(goal & after) - len(goal & before):
        raise ValueError("Subject analysis does not preserve outcomes")
    return [*map(sum, blocks), *result]


def report():
    panel = t.experiment().panel(t.TOOLS)
    if not losses.tools.available(panel):
        return []
    short, target = losses.teacher.teacher()
    docs = losses.tools.tools_for(panel, t.d.ARMS)
    items = []
    for skill in ("search", "reading"):
        for ref, m in [
            (t.d.ZERO, t.d.COPY),
            *((v, t.d.QUIET) for v in t.d.ARMS if v != t.d.QUIET),
        ]:
            x, y = (docs[a][1][0][skill] for a in (ref, m))
            items.append(row(skill, ref, m, *by_subject(target[skill], x, y)))
    budgets = []
    for cost, teacher in ((24, short), (768, target)):
        for skill in ("search", "reading"):
            for m, (_, (scores, _)) in docs.items():
                gold, solved = teacher[skill], scores[skill]
                budgets.append(
                    row(
                        cost,
                        skill,
                        m,
                        len(gold),
                        len(solved & gold),
                        len(gold - solved),
                        len(solved - gold),
                    )
                )
    return [
        TITLE,
        "",
        "Each of the two catalogs contains twelve different subjects. Count only teacher successes. A and B are net changes by catalog. For the central 95% range we resample twelve subjects within each catalog with replacement, keeping all questions about a subject together. The panels were used during development.",
        "",
        *table("Skill/From/To/A/B/Subjects/Up/Tie/Down/Net/Low/High", items, 3),
        "The subject comparison above uses the 768-token teacher. Below, the same 24-token student runs are compared with the two teacher budgets per action. Extra counts student successes outside the teacher set.",
        "",
        *table("Teacher tokens/Skill/File/Teacher/Kept/Lost/Extra", budgets, 3),
    ]
