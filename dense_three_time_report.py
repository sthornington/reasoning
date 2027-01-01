"""Replicated first-token and continuation controls for the same deployed student."""

import dense_three_domain_report as prior
import dense_three_time_trial as study
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Which generation step accounts for the catalog gains?**"
ANCHOR = "which-generation-step-accounts-for-the-catalog-gains"
audit = isolated(prior.tools)
audit.study, audit.fit = study.sessions, study.model


def milestones():
    for c in study.cap.CUTS:
        yield study.trial.marker(c)
        yield study.sessions.engine.marker(c)
        for p in prior.tools.PANELS:
            yield study.sessions.test.marker(c, p)


def joint(answers, roles):
    original = answers[study.BASE]
    full = answers[study.FULL]
    out = []
    for name, before, after in (("Added", original, full), ("Lost", full, original)):
        for k, role in enumerate(prior.ROLES):
            mask = {i for i, r in enumerate(roles) if r == k}
            changed = (after - before) & mask
            out.append(
                row(
                    name,
                    role,
                    len(changed),
                    *(
                        len(answers[a] & changed)
                        for a in (study.FIRST, study.LATER, study.MASK, study.COMBINED)
                    ),
                )
            )
    return out


def history(c):
    study.verify(c)
    z = study.trial.stage(c)
    panel = study.PANEL
    qs, (_, teacher) = prior.reference()
    roles = study.prior.held_roles()
    first = study.BASE
    exact = {}
    rows = []
    for a in study.ORDER[:-1]:
        raw, _signal, seconds, rss = z.checked(panel, a)
        started, exact[a] = prior.outcomes(
            qs, [(text, tokens[-1] == 2) for tokens, text in raw]
        )
        by_role = [sum(int(roles[i] == k) for i in exact[a]) for k in range(3)]
        rows.append(
            row(
                a,
                study.head(c, a).stat().st_size,
                len(started),
                *by_role,
                *prior.tools.prior.retention(exact[first], exact[a], teacher),
                f"{seconds:.2f}",
                f"{rss:.1f}",
            )
        )
    return [
        "Supplied histories. First counts the correct opening action, including either verdict for answers. Catalog, Date and Answer require the exact complete reply and stop. Head bytes exclude the unchanged body. Seconds cover generation and 16 repeats. RSS is peak host process memory in MiB. Each of the original and projected baselines matched its earlier replies. The full histories and comparison traces passed the crossover and rollback checks.",
        "",
        *table(
            "Write/Head bytes/First/Catalog/Date/Answer/Right/Teacher/Kept/Missed/Gained/Lost/Seconds/RSS",
            rows,
            1,
        ),
        "Among exact replies added or lost by Projected relative to Original, how many does each intervention solve? Both comparisons use the same cases, independently of teacher success.",
        "",
        *table(
            "Change/Action/N/Start/Later/Omit/Omit projected", joint(exact, roles), 2
        ),
    ]


def report():
    cuts = [c for c in study.cap.CUTS if study.trial.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Original and Projected use the respective opening rows at every generation step. Start uses Projected only for the first token. Later uses it only for subsequent tokens. These diagnostic switches require 25,344 additional coefficients. Omit and Omit projected remove those three candidates after the first token without adding weights. All treatments choose their own actions, argument lengths and stops.",
        "",
    ]
    for c in cuts:
        out.extend([f"**{c}**", "", *history(c)])
        if study.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Original")
                for line in audit.tools(c)
            )
        panels = [
            p for p in prior.tools.PANELS if study.sessions.test.marker(c, p).exists()
        ]
        if panels:
            out.extend(
                [
                    "Unaided reasoning checks with original and projected references and exact rollback.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [x for p in panels for x in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
