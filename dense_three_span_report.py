"""Name length, autonomous calls, transfer to rainfall and paired teacher gaps."""

import dense_three_compare_report as previous
import dense_three_span_audit as audit
import dense_three_span_teacher as reference
import dense_three_span_transfer_report as transfer
from dense_channel_report import table
from followups import row

x = reference.trial
d, e, t = x.d, x.edit, x.t
TITLE = "**Can the same number of weights handle longer search arguments?**"


def milestones():
    yield audit.READY
    yield e.READY
    yield x.sessions().marker(e.RESET)
    yield x.stage().marker(e.RESET)
    yield reference.DEST
    yield transfer.trial.stage().marker(transfer.trial.RESET)


def names():
    if not audit.READY.exists():
        return []
    old = d.tools.stage()
    old.checked(t.e.RESET)
    old.checked(t.e.CROSS)
    groups = [("Original", old, t.e.CROSS)]
    if x.sessions().marker(e.RESET).exists():
        x.sessions().checked(e.RESET)
        groups.extend((arm, x.sessions(), arm) for arm in e.ORDER[:-1])
    rows = []
    for label, z, arm in groups:
        if label != "Original":
            z.checked(arm)
        for i, counts in enumerate(audit.score(z, arm), 1):
            rows.append(row(label, i, *counts))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-same-number-of-weights-handle-longer-search-arguments). Retrospective audit of all 144 opening requests requiring the local catalog, including cases missed by the teacher. Original is the comparison before the task detector and source refit. Length counts tokens in the name. Verb checks both tokens of the action, First also requires the first name token and Exact requires the complete request and a stop. Wrong second and Stopped count longer names with a correct first name token. Stopped is a subset of Wrong second.",
        "",
        '<a id="can-the-same-number-of-weights-handle-longer-search-arguments"></a>',
        "",
        *table("Head/Length/Total/Verb/First/Exact/Wrong second/Stopped", rows, 1),
    ]


def success(rows, qs):
    if len(rows) != len(qs):
        raise ValueError("Missing prompt")
    return {
        i
        for i, ((answer, ended), q) in enumerate(zip(rows, qs, strict=True))
        if ended and answer.strip() == q["gold"]
    }


def counts(hits, qs):
    if len(qs) != d.EXAM or not hits <= set(range(d.EXAM)):
        raise ValueError("Incomplete domain")
    roles = [q["gold"].split()[0] for q in qs]
    fact, web = [sum(roles[i] == k for i in hits) for k in ("FACT", "WEB")]
    lengths = [
        sum(roles[i] == "FACT" and qs[i]["index"] % 3 == k for i in hits)
        for k in range(3)
    ]
    complete = [
        {i + k + shift for shift in (0, 10, 20, 30)}
        for i in range(0, len(qs), 40)
        for k in (5, 7, 8, 9)
    ]
    if any(roles[j] not in ("YES", "NO") for group in complete for j in group):
        raise ValueError("Wrong decision group")
    return [
        len(hits),
        fact,
        *lengths,
        web,
        len(hits) - fact - web,
        sum(group <= hits for group in complete),
    ]


def fresh():
    if not x.stage().marker(e.RESET).is_file():
        return []
    x.checked(e.RESET)
    qs = reference.exam()
    outcomes, short = [], []
    questions = t.b.confirm.questions()
    br = previous.br
    goal = br.scoring.score(
        questions,
        t.b.confirm.study().teacher().checked(t.b.t.s.TEST)["rows"],
        t.b.t.KINDS,
    )[1]
    before = t.checked(t.e.BASE)[0][-384:]
    base = br.score(questions, br.decode(questions, before), goal)[2]
    results = {}
    for arm in e.ORDER[:-1]:
        items, sec, rss = x.checked(arm)
        results[arm] = [(text, tokens[-1] == 2) for tokens, text in items[:-384]]
        valid, _, hit = br.score(questions, br.decode(questions, items[-384:]), goal)
        n = x.N + len(t.b.d.source.repeats(x.N))
        short.append(
            row(
                arm,
                sum(a != b for a, b in zip(items[-384:], before, strict=True)),
                valid,
                *(
                    v
                    for u in br.scoring.UNITS[:3]
                    for v in previous.previous.old.change(hit[u], base[u])
                ),
                f"{1000 * sec / n:.2f}",
                f"{rss:.1f}",
            )
        )
    if reference.DEST.is_file():
        results["120B"] = [
            (text, done) for _, text, _, done in reference.checked()["rows"]
        ]
    compared = []
    for i, domain in enumerate(("Quakes", "Rain")):
        part = slice(i * d.EXAM, (i + 1) * d.EXAM)
        q = qs[part]
        answers = {key: success(rows[part], q) for key, rows in results.items()}
        for key, hit in answers.items():
            outcomes.append(row(domain, key, *counts(hit, q)))
        if "120B" in answers:
            teacher = answers["120B"]
            for key in e.ORDER[:-1]:
                matched = answers[key] & teacher
                prior = answers[e.BASE] & teacher
                compared.append(
                    row(
                        domain,
                        key,
                        len(teacher),
                        len(matched),
                        len(teacher - matched),
                        len(answers[key] - teacher),
                        len(matched - prior),
                        len(prior - matched),
                    )
                )
    return [
        "The student generated all 1,344 original replies again after restoration. Each new domain uses 480 supplied histories across 12 subjects. All requires a complete reply and termination within 24 tokens. FACT covers 144 catalog requests, split equally by name length. WEB covers 144 month requests. Decide covers 192 verdicts with supporting values. Four requires both thresholds in both instruction directions for a given subject and evidence state, out of 48 groups.",
        "",
        *table("Domain/Head/All/FACT/One/Two/Three/WEB/Decide/Four", outcomes, 2),
        "Earlier reasoning on 384 prompts. Changed compares with the zero-gain student. Gains and losses are against that same reference within teacher successes. Mean elapsed time per request and peak process RSS in MiB cover all 1,344 generations and repeats.",
        "",
        *table(
            "Head/Changed/Valid/Answers/Gained/Lost/Reversals/Gained/Lost/Four/Gained/Lost/ms per request/RSS",
            short,
            1,
        ),
        *(
            [
                "The 120B teacher received the same 960 histories with the same 24-token direct limit. Student only counts correct replies missed by the teacher. Gained and Lost compare retained teacher successes with Prior.",
                "",
                *table(
                    "Domain/Head/Teacher/Retained/Missed/Student only/Gained/Lost",
                    compared,
                    2,
                ),
            ]
            if compared
            else []
        ),
    ]


def report():
    out = names()
    if not e.READY.exists() or not out:
        return out
    a, b, n, u, v = e.checked()["fit"]
    return [
        *out,
        f"Prior includes the task detector and source refit. Source replaces three action rows. Fields replaces twenty rows for generating arguments, formatting and stopping. Joint combines them. All use 1,815,547,392 parameters and 870,546,524 bytes before runner code. On development inputs the new rows selected {a} of 960 opening actions and {b} of 1,104 continuation positions. They fired on {n} of 1,632 unrelated positions. The second and third name tokens were selected on {u} of 32 and {v} of 16 training prefixes.",
        "",
        *previous.actions.evidence_rows("the longer arguments", x.sessions(), e.ORDER),
        *fresh(),
        *transfer.report(),
    ]
