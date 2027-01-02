"""New problems and a third form of each task after locking the projection weights."""

import dense_three_action_port_report as first
import dense_three_action_repeat as trial
from dense_channel_report import table
from followups import row

r, p, fit = trial.r, trial.p, trial.fit
TITLE = "**Does pooled action training repeat on new problems?**"
ANCHOR = "does-pooled-action-training-repeat-on-new-problems"


def milestones():
    for s in r.TEST:
        yield trial.cpu().marker(s)
        for mode in p.ref.MODES:
            yield r.reference(s).marker(mode)
    for a in r.ARMS:
        yield trial.marker(a)


def common(data, forms):
    if not forms:
        raise ValueError("No wording")
    return tuple(
        set.intersection(*items)
        for items in zip(*(first.sets(data[s]) for s in forms), strict=True)
    )


def models():
    records = {}
    if all(trial.cpu().marker(s).is_file() for s in r.TEST):
        for a in r.ARMS[:-1]:
            records["CPU 15", a] = {s: trial.cpu().checked(s)[a] for s in r.TEST}
    if trial.marker(fit.RESET).is_file():
        trial.checked(fit.RESET)
        for a in r.ARMS[:-1]:
            records["GPU 11", a] = trial.checked(a)[0]
    return records


def report():
    data = models()
    if not data:
        return []
    refs = {
        mode: {
            s: r.reference(s).checked(mode)
            for s in r.TEST
            if r.reference(s).marker(mode).is_file()
        }
        for mode in p.ref.MODES
    }
    forms = {**{s: (s,) for s in r.TEST}, "both": r.TEST[:2], "all": r.TEST}
    counts, kept, skills = [], [], []
    for (backend, a), values in data.items():
        for key, ids in forms.items():
            current = common(values, ids)
            base = common(data[backend, fit.BASE], ids)
            counts.append(
                row(
                    backend,
                    a,
                    key,
                    *(
                        x
                        for k, j in zip(current, base, strict=True)
                        for x in (len(k), len(k - j), len(j - k))
                    ),
                )
            )
            for mode, record in refs.items():
                if not set(ids) <= record.keys():
                    continue
                target = common(record, ids)

                def retained(x, orig, teacher):
                    return (
                        len(teacher),
                        len(x & teacher),
                        len(teacher - x),
                        len((x - orig) & teacher),
                        len((orig - x) & teacher),
                    )

                kept.append(
                    row(
                        backend,
                        a,
                        key,
                        mode,
                        *(
                            v
                            for triple in zip(current, base, target, strict=True)
                            for v in retained(*triple)
                        ),
                    )
                )
                if key in ("both", "all") and mode == p.ref.LONG:
                    for skill in r.q.SKILLS:

                        def within(vals, s=skill):
                            return {v for k, v in vals if k == s}

                        skills.append(
                            row(
                                backend,
                                a,
                                key,
                                skill,
                                *(
                                    v
                                    for triple in zip(
                                        current, base, target, strict=True
                                    )
                                    for v in retained(*map(within, triple))
                                ),
                            )
                        )
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Same weights on new families. Both requires success in the first two forms. All additionally requires the third form. One pair then requires six correct decisions. Gains and losses compare with the original weights within each backend.",
        "",
        *table(
            "Backend/Weights/Form/Right/Gained/Lost/Pairs/Pairs gained/Pairs lost",
            counts,
            3,
        ),
        "Within the teacher’s repeated successes, kept and missing count student outcomes. Gained and lost compare the same teacher cases before and after the edit.",
        "",
        *table(
            "Backend/Weights/Form/Teacher/Right/Kept/Missing/Gained/Lost/Pairs/Kept/Missing/Gained/Lost",
            kept,
            4,
        ),
        *table(
            "Backend/Weights/Form/Skill/Right/Kept/Missing/Gained/Lost/Pairs/Kept/Missing/Gained/Lost",
            skills,
            4,
        ),
    ]
