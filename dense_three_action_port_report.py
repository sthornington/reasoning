"""Require the same decisions to survive paraphrases and device changes."""

import dense_three_action_port as m
import dense_three_policy_report as past
from dense_channel_report import table
from followups import row

fit, p, t = m.fit, m.p, m.t
q = t.q
TITLE = "**Can one set of action weights work across two backends?**"
ANCHOR = "can-one-set-of-action-weights-work-across-two-backends"


def milestones():
    yield fit.DONE
    for s in p.TEST:
        yield m.cpu().marker(s)
        for mode in p.ref.MODES:
            yield p.reference(s).marker(mode)
    for a in fit.ARMS:
        yield m.marker(a)


def sets(results):
    d = past.decisions(results)
    return tuple({(k, v) for k, r in d.items() for v in r[i]} for i in (0, 1))


def intersect(panels):
    if set(panels) != set(p.TEST):
        raise ValueError("Need both wordings")
    return tuple(a & b for a, b in zip(*(sets(panels[s]) for s in p.TEST), strict=True))


def counts(current, ref):
    return (
        len(current),
        len(ref),
        len(current & ref),
        len(ref - current),
        len(current - ref),
    )


def reference(mode):
    refs = {s: p.reference(s) for s in p.TEST}
    if not all(r.marker(mode).is_file() for r in refs.values()):
        return None
    return {s: ref.checked(mode) for s, ref in refs.items()}


def gather():
    data = {}
    if all(m.cpu().marker(s).is_file() for s in p.TEST):
        values = {s: m.cpu().checked(s) for s in p.TEST}
        for s in p.TEST:
            if values[s][fit.BASE] != m.e.checked(s)[fit.f.BASE]:
                raise ValueError("Unmatched first arm")
        data["CPU 15"] = {
            a: {s: v[a] for s, v in values.items()} for a in fit.ARMS[:-1]
        }
    if m.marker(fit.RESET).is_file():
        m.checked(fit.RESET)
        data["GPU 11"] = {a: m.checked(a)[0] for a in fit.ARMS[:-1]}
    return data


def report():
    if not fit.DONE.exists():
        return []
    stats = fit.checked()["stats"]
    training = [row(a, *stats[a][:3], f"{stats[a][3]:.5g}") for a in fit.ARMS[:-1]]
    by_skill, changes, kept, shared, cross, arithmetic = [], [], [], [], [], []
    for backend, arms in gather().items():
        for a, v in arms.items():
            for s in p.TEST:
                prev = past.decisions(arms[fit.BASE][s])
                current = past.decisions(v[s])
                wins, full = sets(v[s])
                base, paired = sets(arms[fit.BASE][s])
                changes.append(
                    row(
                        backend,
                        a,
                        s,
                        len(wins),
                        len(full),
                        len(wins - base),
                        len(base - wins),
                        len(full - paired),
                        len(paired - full),
                    )
                )
                for k in q.SKILLS:
                    x, y, g = current[k]
                    b, h, _ = prev[k]
                    by_skill.append(
                        row(
                            backend,
                            a,
                            s,
                            k,
                            len(x),
                            len(y),
                            len(x - b),
                            len(b - x),
                            len(y - h),
                            len(h - y),
                            g if g is not None else "",
                        )
                    )
            for mode in p.ref.MODES:
                ref = reference(mode)
                if not ref:
                    continue
                for s in (*p.TEST, "both"):
                    source = intersect(ref) if s == "both" else sets(ref[s])
                    target = intersect(v) if s == "both" else sets(v[s])
                    kept.append(
                        row(
                            backend,
                            a,
                            mode,
                            s,
                            *counts(target[0], source[0]),
                            *counts(target[1], source[1]),
                        )
                    )
                    if s == "both" and mode == p.ref.LONG:
                        for k in q.SKILLS:

                            def part(values, skill=k):
                                return {v for key, v in values if key == skill}

                            shared.append(
                                row(
                                    backend,
                                    a,
                                    k,
                                    *counts(part(target[0]), part(source[0])),
                                    *counts(part(target[1]), part(source[1])),
                                )
                            )
            if backend == "CPU 15":
                for s in m.e.NUMERIC:
                    vals = m.cpu().checked(s)[a]
                    arithmetic.append(row(a, s, *m.e.tally(s, vals)))
            else:
                for s in p.TEST:
                    cpu = m.cpu().checked(s)[a]
                    agree = sum(x == y for x, y in zip(cpu[1], v[s][1], strict=True))
                    left, right = sets(cpu), sets(v[s])
                    cross.append(
                        row(
                            a,
                            s,
                            agree,
                            *counts(left[0], right[0]),
                            *counts(left[1], right[1]),
                        )
                    )
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Training uses 324 matched decisions. Bias translates the input mean. CPU-fit switches to CPU activations. Pool gives equal weight to both device traces. Project removes the span of their prompt-specific differences. Shuffled mismatches those differences within the same skill and turn. Max gap is the largest absolute score difference on the paired training states.",
        "",
        *table("Weights/CPU matches/GPU matches/Same action/Max gap", training, 1),
        "Changes within each backend use the original GPU-trained weights as the reference. CPU 15 uses stored states. GPU 11 runs the shortened model in a new process. Each system earns its observations from its own opening actions. The two backends also differ in depth, so interpret any cross-device gaps alongside the independent depth checks.",
        "",
        *table(
            "Backend/Weights/Test/Right/Pairs/Gained/Lost/Pairs gained/Pairs lost",
            changes,
            3,
        ),
        *table(
            "Backend/Weights/Test/Skill/Right/Pairs/Gained/Lost/Pairs gained/Pairs lost/Open",
            by_skill,
            4,
        ),
        "Both requires success on the same question in both wordings. For pairs this means four correct decisions. Kept compares successes common to student and teacher. Missing counts teacher successes lost. Extra counts successes unique to the student.",
        "",
        *table(
            "Backend/Weights/Teacher/Test/Right/Teacher/Kept/Missing/Extra/Pairs/Teacher pairs/Kept pairs/Missing pairs/Extra pairs",
            kept,
            4,
        ),
        "Requiring both wordings against the deliberating teacher, by skill.",
        "",
        *table(
            "Backend/Weights/Skill/Right/Teacher/Kept/Missing/Extra/Pairs/Teacher pairs/Kept pairs/Missing pairs/Extra pairs",
            shared,
            3,
        ),
        *table(
            "Weights/Test/Agree of 288/CPU right/GPU right/Shared/GPU only/CPU only/CPU pairs/GPU pairs/Shared pairs/GPU only pairs/CPU only pairs",
            cross,
            2,
        ),
        "Additional arithmetic checks on CPU. Each condition has 384 questions, 64 switch pairs and 128 stable controls.",
        "",
        *table(
            "Weights/Test/Right/Switch/Stable/False changes/Reversed/Other",
            arithmetic,
            2,
        ),
    ]
