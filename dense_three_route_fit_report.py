"""Score independent tool decisions, full commands and protected reasoning."""

from collections import Counter

import dense_three_bridge_report as br
import dense_three_finish_tools_report as old
import dense_three_route_tools as tools
from dense_channel_report import table
from followups import row

trial, edit, f, tr = tools.trial, tools.edit, tools.f, tools.tr
TITLE = "**Can the shorter file finish a command and still stop after a short answer?**"


def milestones():
    for key in f.CUTS:
        yield edit.marker(key)
        yield trial.marker(key, edit.RESET)
        yield tools.stage(key).marker(edit.RESET)


FIELDS = ("choice", "verb", "name", "year", "month", "card", "value", "format", "end")


def first_error(kind, expected, output):
    if kind == "FACT":
        fields = ["choice", "verb", "name", "end"]
    elif kind == "WEB":
        fields = [
            "choice",
            "verb",
            "format",
            *["year"] * 4,
            "format",
            "month",
            "month",
            "end",
        ]
    elif kind in ("YES", "NO"):
        fields = [
            "choice",
            "format",
            "card",
            "card",
            "card",
            "format",
            "value",
            "format",
            "value",
            "end",
        ]
    else:
        raise ValueError("Unexpected command")
    if len(fields) != len(expected) or expected[-1] != 2:
        raise ValueError("Unexpected command layout")
    for i, target in enumerate(expected):
        if i >= len(output) or output[i] != target:
            return fields[i]
    return "exact" if len(output) == len(expected) else "end"


def command_counts(items):
    counts = Counter()
    for q in tr.commands.p.checked()[tr.commands.p.N_TRAIN :]:
        tok = items[q["index"] - trial.FIRST][0]
        counts[first_error(q["kind"], q["ids"], tok)] += 1
        counts["ended"] += tok[-1] == 2
    return counts


def commands(items):
    counts = command_counts(items)
    return counts["exact"], counts["ended"]


def generated(key):
    if not trial.marker(key, edit.RESET).is_file():
        return []
    trial.checked(key, edit.RESET)
    qs = tr.b.confirm.questions()
    goal = br.scoring.score(
        qs, tr.b.confirm.study().teacher().checked(tr.b.t.s.TEST)["rows"], tr.b.t.KINDS
    )[1]
    index = tr.commands.manifest()[0]
    history = tr.probe.states.checked()
    original = trial.reference.winners(tr.checked(key))
    scored, prior, errors = [], [], []
    for arm in edit.ORDER[:-1]:
        items, sec, rss = trial.checked(key, arm)
        predicted = original.copy()
        for i, (tok, _) in zip(trial.held(), items[: -trial.SHORT], strict=True):
            predicted[i] = tok[0]
        scores = trial.reference.score(predicted, index, history)
        counts = command_counts(items)
        exact, ended = counts["exact"], counts["ended"]
        errors.append(row(arm, *(counts[k] for k in FIELDS), exact))
        n = trial.COUNT + len(tr.b.d.source.repeats(trial.COUNT))
        scored.append(
            row(arm, *scores, exact, ended, f"{1000 * sec / n:.2f}", f"{rss:.1f}")
        )
        valid, _, hit = br.score(qs, br.decode(qs, items[-trial.SHORT :]), goal)
        if arm == edit.BASE:
            before = hit
        prior.append(
            row(
                arm,
                valid,
                *(
                    v
                    for u in br.scoring.UNITS[:3]
                    for v in (
                        len(hit[u]),
                        len(hit[u] - before[u]),
                        len(before[u] - hit[u]),
                    )
                ),
            )
        )
    return [
        f"Independent generation at {key} with exact restoration. Base is twice the stopping correction. Off disables it. Continue changes stopping within tool arguments. Choose changes the opening action. Both combines them. Swap exchanges the two source directions in Both. All use identical parameter counts and bytes.",
        "",
        "Search and Decide are correct initial tokens among 192 histories each. Four requires all initial evidence states, out of 48 groups. On 48 held commands with correct earlier tokens, Opening, Verb, Argument and End have 48, 24, 300 and 48 positions respectively. Early counts premature stops and Entire requires every forced step correct. Exact measures the whole independently generated token sequence and Ended counts terminations within budget. Timing includes repeats, peak resident memory is in MiB.",
        "",
        *table(
            "Edit/Search/Decide/Four/Opening/Verb/Argument/End/Early/Entire/Exact/Ended/ms per request/RSS",
            scored,
            1,
        ),
        "First mismatch in each of the 48 independently generated commands. Format includes spaces and punctuation. An early stop counts against the field that should have been written next.",
        "",
        *table(
            "Edit/Choice/Verb/Name/Year/Month/Card/Value/Format/End/Exact", errors, 1
        ),
        "Separate short-answer comparison. Teacher successes and changes relative to Base on the 384 previously inspected prompts.",
        "",
        *table(
            "Edit/Valid/Answers/Gained/Lost/Reversals/Gained/Lost/Four/Gained/Lost",
            prior,
            1,
        ),
    ]


def evidence(key):
    return evidence_rows(key, tools.stage(key), tools.ORDER)


def evidence_rows(key, session, order):
    if not session.marker(order[-1]).is_file():
        return []
    session.checked(order[-1])
    goal = tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[1]
    results, rows = {}, []
    for arm in order[:-1]:
        hits, seq, doc, sec, replies = session.checked(arm)
        now = [hits[u] & goal[u] for u in ("search", "reading")]
        opening = old.openings(doc, replies)
        if arm == order[0]:
            before, prior = now, opening
        results[arm] = br.steps.stages(seq, doc, goal["search"], now[0])
        values = [
            v
            for a, b in zip(now, before, strict=True)
            for v in (len(a), len(a - b), len(b - a))
        ]
        rows.append(
            row(arm, *values, old.opening_comparison(prior, opening)[2], f"{sec:.2f}")
        )
    return [
        f"Autonomous evidence sessions for {key}. Base is the original reference for all changes. Searches and readings count retained successes among 188 and 48 solved by the teacher. Earlier stops compare the first reply on all 240 prompts with Base. Reloading Base reproduced the original trajectories.",
        "",
        *table(
            "File/Search/Gained/Lost/Reading/Gained/Lost/Earlier stops/Seconds", rows, 1
        ),
        *br.steps.report(results, order[0]),
    ]


def report():
    rows = []
    for key in f.CUTS:
        if edit.marker(key).is_file():
            rec = edit.checked(key, verify=True)
            rows.append(row(key, *(f"{v:.5f}" for v in rec["stats"])))
    if not rows:
        return []
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-shorter-file-finish-a-command-and-still-stop-after-a-short-answer). "
        "Training diagnostics after reopening each file. The changes are mean absolute target shifts in logit units. Error is relative residual norm. Rounding measures relative output change after serialization. Drift is the largest estimated change on the protected short prompts, their continuations and command endings.",
        "",
        *table(
            "File/Continue change/Error/Choose change/Error/Rounding/Drift", rows, 1
        ),
        *(line for key in f.CUTS for line in generated(key)),
        *(line for key in f.CUTS for line in evidence(key)),
    ]
