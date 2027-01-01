"""Audit the fixed-capacity source and task detector factorial against the two references."""

import dense_three_compare_repeat as x
import dense_three_compare_report as prior
from dense_channel_report import table
from followups import row

t, e, edit = x.t, x.e, x.edit
TITLE = "**Can the model stop calling tools on unrelated questions?**"


def milestones():
    yield edit.READY
    yield x.stage().marker(edit.RESET)


def error_counts(items, truth):
    if len(items) != len(truth):
        raise ValueError("Wrong decisions")
    counts = [0] * 5
    search = {t.c.s.WORDS[k][0] for k in e.TAGS[:2]}
    verdict = {t.c.s.WORDS[k][0] for k in e.TAGS[2:]}
    for (tok, _), y in zip(items, truth, strict=True):
        if tok[0] in search:
            counts[0] += 1
        elif tok[0] not in verdict:
            counts[1] += 1
        elif tok[0] != y[0]:
            counts[2] += 1
        elif list(tok) != y:
            counts[3] += 1
        else:
            counts[4] += 1
    return counts


def report():
    if not edit.READY.is_file():
        return []
    a, b, m, w = edit.checked()["stats"]
    out = [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-model-stop-calling-tools-on-unrelated-questions). Prior uses the learned comparison. Gate changes one inactive row to detect whether a tool command is appropriate. Mix retrains only the three action rows. Both combines the changes. The comparison and copying weights are fixed.",
        "",
        f"Training diagnostics. The detector accepted {a} of 1,128 command states, {b} of 1,632 unrelated states and {m} of 384 additional openings. The refitted action rows chose the intended category on {w} of 384 additional openings.",
        "",
    ]
    if not x.stage().marker(edit.RESET).exists():
        return out
    x.checked(edit.RESET)
    qs = t.b.confirm.questions()
    goal = prior.br.scoring.score(
        qs, t.b.confirm.study().teacher().checked(t.b.t.s.TEST)["rows"], t.b.t.KINDS
    )[1]
    baseline = t.checked(e.BASE)[0][840:]
    before = prior.br.score(qs, prior.br.decode(qs, baseline), goal)[2]
    truth = [y for _, y in t.c.checked()[192:]]
    rows, actions, retained = [], [], []
    for arm in edit.ORDER[:-1]:
        items, sec, rss = x.checked(arm)
        both = prior.scores(items[:192], truth)
        rows.append(row(arm, *error_counts(items[:192], truth), *both[-3:]))
        actions.append(
            row(arm, *prior.histories(items[192:576]), *prior.changed(items[576:840]))
        )
        valid, _, hit = prior.br.score(qs, prior.br.decode(qs, items[840:]), goal)
        n = t.N + len(t.b.d.source.repeats(t.N))
        retained.append(
            row(
                arm,
                sum(a != b for a, b in zip(items[840:], baseline, strict=True)),
                valid,
                *(
                    z
                    for u in prior.br.scoring.UNITS[:3]
                    for z in prior.previous.old.change(hit[u], before[u])
                ),
                f"{1000 * sec / n:.2f}",
                f"{rss:.1f}",
            )
        )
    return out + [
        "Replicated all 1,224 outputs of Compare and restored them after the edits. On the same 192 comparisons, Search is a needless lookup. Other is an unrecognized opening. Wrong counts the wrong verdict and Detail counts a correct verdict with an incomplete or incorrect remainder. Whole requires the full independent decision. Reading and Threshold require both sides of the change out of 48 pairs each. Eight requires all changes for a subject and wording, out of 24.",
        "",
        *table("Head/Search/Other/Wrong/Detail/Whole/Reading/Threshold/Eight", rows, 1),
        "Whole commands on the same 48 previous histories, 384 evidence histories, 96 order pairs and 72 name changes as in the preceding comparison.",
        "",
        *table(
            "Head/Earlier/All/FACT/WEB/YES/NO/Four/Order/Eight/Name/Triples", actions, 1
        ),
        "Short answers compared with the zero-gain student. Changed and Valid cover 384. Answers, reversals and complete sets are restricted to teacher successes. Mean time per request and peak process RSS in MiB include all 1,224 prompts and repeats.",
        "",
        *table(
            "Head/Changed/Valid/Answers/Gained/Lost/Reversals/Gained/Lost/Four/Gained/Lost/ms per request/RSS",
            retained,
            1,
        ),
    ]
