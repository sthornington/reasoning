"""Aggregate the CPU-only GGUF runs one complete wording at a time."""

import dense_reasoning_cpu as c
import dense_three_action_exit_report as prior
from dense_channel_report import table
from followups import row

s, b, t = c.source, c.b, c.test
ANCHOR = "what-does-the-compressed-model-retain-on-cpu"


def milestones():
    yield s.DONE
    for kind in s.FORMATS:
        for p in t.PANELS:
            for form in b.FORMS:
                yield c.marker(kind, p, form)


def hardware():
    """Use the same GGUF on both devices and match follow-ups by request."""
    import dense_reasoning_lattice_eval as gpu

    data = []
    kind = gpu.pack.MAIN
    for panel in t.PANELS:
        if not gpu.marker(gpu.BASE, panel).exists() or not all(
            c.marker(kind, panel, form).exists() for form in b.FORMS
        ):
            continue
        if gpu.checked(gpu.BASE, panel)["model"] != s.meta(kind)["sha256"]:
            raise ValueError("Different file on GPU")
        cohort = t.cohort(panel)
        replies, outcomes = [], []
        for cpu in (False, True):
            answers, trials = {}, {}
            for form in b.FORMS:
                if cpu:
                    c.checked(kind, panel, form)
                unit = (
                    c.trial(kind, panel, form)
                    if cpu
                    else gpu.trial(gpu.BASE, panel, form)
                )
                trials[form] = unit.checked(c.MODE)
                _, initial, follow, _ = trials[form]
                cases = cohort.panel(form)
                prompts = b.q.first(cases) + b.q.advance(cases, initial)
                for prompt, (text, _, stop) in zip(
                    prompts, initial + follow, strict=True
                ):
                    answers[form, prompt] = text, stop
            replies.append(answers)
            outcomes.append(prior.outcomes(trials, b.FORMS, b.q.N))
        target = prior.outcomes(
            {f: cohort.reference(f).checked(b.LONG) for f in b.FORMS}, b.FORMS, b.q.N
        )
        a, z = replies
        common = a.keys() & z.keys()
        values = []
        for i in (0, 1):
            gpu_set, cpu_set = (v[i] & target[i] for v in outcomes)
            values.extend(
                (len(gpu_set & cpu_set), len(gpu_set - cpu_set), len(cpu_set - gpu_set))
            )
        data.append(
            row(
                panel,
                len(common),
                sum(a[k] != z[k] for k in common),
                len(a) - len(common),
                len(z) - len(common),
                *values,
            )
        )
    if not data:
        return []
    return [
        "For the same unedited Q4_K_M file on both devices, compare text and stop status only on common requests. Extra calls reflect different earned turns. Compare teacher successes by identity, requiring all three wordings first for individual cases and then for complete pairs.",
        "",
        *table(
            "Panel/Common calls/Replies changed/GPU extra/CPU extra/Cases both/Cases GPU only/Cases CPU only/Pairs both/Pairs GPU only/Pairs CPU only",
            data,
            1,
        ),
    ]


def report(assessment):
    if not s.DONE.exists():
        return []
    from dense_reasoning_actions import replay

    s.checked()
    times, totals, detail, deltas, parser = [], [], [], [], []
    for panel in t.PANELS:
        cohort = t.cohort(panel)
        groups = {}
        for kind in s.FORMATS:
            student = {}
            teacher = {}
            for form in b.FORMS:
                if not c.marker(kind, panel, form).exists():
                    break
                info = c.checked(kind, panel, form)
                trial = c.trial(kind, panel, form).checked(c.MODE)
                times.append(
                    row(
                        panel,
                        kind,
                        form,
                        s.meta(kind)["bytes"],
                        info["peak"],
                        f"{info['startup']:.2f}",
                        info["count"],
                        info["tokens"],
                        f"{trial[3]:.1f}",
                    )
                )
                student[form] = trial
                teacher[form] = cohort.reference(form).checked(b.LONG)
                forms = tuple(student)
                label = panel + " " + kind
                total, skills, _ = assessment(
                    label, forms, cohort.panel, student, teacher
                )
                totals.append(total)
                detail.extend(skills)

                def pairs(values, subset=forms):
                    return prior.outcomes(values, subset, b.q.N)[1]

                goal = pairs(teacher)
                strict = pairs(student) & goal
                original = pairs({f: t.original(panel, f) for f in forms}) & goal
                groups[kind, forms] = strict
                deltas.append(
                    row(
                        panel,
                        len(forms),
                        kind,
                        "GPU original",
                        *prior.difference(original, strict, b.q.N),
                    )
                )
                if all((key, forms) in groups for key in s.FORMATS):
                    deltas.append(
                        row(
                            panel,
                            len(forms),
                            s.FORMATS[0],
                            "CPU BF16",
                            *prior.difference(
                                groups["BF16", forms],
                                groups[s.FORMATS[0], forms],
                                b.q.N,
                            ),
                        )
                    )
                after = [
                    pairs({f: replay(cohort.panel(f), v[f]) for f in forms})
                    for v in (student, teacher)
                ]
                parser.append(
                    row(
                        panel,
                        kind,
                        len(forms),
                        len(strict),
                        len(after[0] & after[1]),
                        len(after[1] - after[0]),
                    )
                )
    return [
        f"**What does the compressed model retain on CPU?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        f"Verified {len(s.checked()):,} direct requests and the unedited {s.TEXT:,}-parameter text export against the original source. Each CPU worker verifies the embedded tokenizer on all possible observations before the first request. Only complete wordings with a verified resource measurement enter the tables. Scores are cumulative within each panel. The GPU comparison includes a change in runtime. The CPU BF16 control uses the same runtime as Q4_K_M.",
        "",
        "Peak is the server process’s resident high-water mark. Startup measures time to server readiness, before tokenizer verification. Generation includes the first inference, prompt processing, local requests and decoding with prompt caching disabled. The CPU shares physical memory with the GPU campaign.",
        "",
        *table(
            "Panel/File/Wording/File bytes/Peak bytes/Startup seconds/Calls/Tokens/Generation seconds",
            times,
            3,
        ),
        *table(
            "Panel and file/Forms/Calls/Tokens/Limit/Seconds/Right/Teacher right/Kept/Lost/Pairs/Teacher pairs/Kept/Lost",
            totals,
            1,
        ),
        *table("Panel/Forms/File/Reference/Both/Gained/Lost/Net/Low/High", deltas, 4),
        *hardware(),
        *table(
            "Panel and file/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            detail,
            3,
        ),
        *table(
            "Panel/File/Forms/Strict teacher pairs kept/Parsed pairs kept/Parsed teacher pairs lost",
            parser,
            2,
        ),
    ]
