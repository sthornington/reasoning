"""Group removal, scale correction and independent generation at 2.28B."""

from collections import Counter
from itertools import combinations
from statistics import mean

import dense_scale_cut_trace as native
import dense_scale_cut_trial as trial
import dense_switch_repeat_report as y
from dense_channel_report import table
from dense_joint_report import retained
from dense_switch_fit import response
from followups import row

d, q = trial.d, trial.prior
c, f = d.c, d.f
START = "**What does fitting the surviving block scales preserve at 2.28B?**"


def reference(m):
    return "pair" if m.endswith("-pair") else "padded"


def premise_results(qs, answers):
    """Count complete changes on identical instructions with opposite premises."""
    partners = f.pairs.partners(qs)
    votes = []
    for q, (uid, text, _, done, _) in zip(qs, answers, strict=True):
        if uid != q.uid:
            raise ValueError("Mismatched premise")
        votes.append(response(q, text) if done else 0)
    changes = []
    directions = Counter()
    by_code = Counter()
    for i, q in enumerate(qs):
        if q.side:
            continue
        j = partners[i]
        x, y = votes[i], votes[j]
        correct = response(q, q.answer)
        if x == correct and y == -correct:
            directions[q.group, q.code] += 1
            by_code[q.code] += 1
        changes.append(
            (
                not x or not y,
                bool(x and x == y),
                x == correct and y == -correct,
                x == -correct and y == correct,
            )
        )
    counts = list(map(sum, zip(*changes, strict=True)))
    if 2 * sum(counts) != len(qs):
        raise ValueError("Incomplete premise accounting")
    detail = [by_code[code] for code in ("word", "ab", "ba")]
    if sum(detail) != counts[2] or any(n > 2 for n in directions.values()):
        raise ValueError("Unmatched premise groups")
    return counts, [
        *detail,
        len({group for group, _ in directions}),
        sum(n == 2 for n in directions.values()),
    ]


def premise_pairs(qs, answers):
    return premise_results(qs, answers)[0]


def comparisons():
    results = []
    costs = []
    contrasts = []
    directions = []
    for panel in (q.FIRST, q.SECOND):
        b = trial.experiment().panel(panel)
        if not b.marker(c.RESET).is_file():
            continue
        stage = b.stage()
        stage.checked(c.RESET)
        qs = b.old.s.study()[q.x.s.TEST]
        score = y.w.metrics if panel == q.FIRST else y.scorer()
        old = q.x.q.replay().stage() if panel == q.FIRST else q.x.student()
        files = {
            "padded": old.checked("padded"),
            "pair": q.panel(panel).stage().checked("guard-quarter"),
        }
        files.update({m: stage.checked(m) for m in d.ARMS})
        for m, item in files.items():
            ref = reference(m) if m in d.ARMS else m
            answers = item["rows"]
            stats = score(qs, answers)
            counts, detail = premise_results(qs, answers)
            contrasts.append(row(m, panel, *counts))
            directions.append(row(m, panel, *detail))
            costs.append(
                row(
                    m,
                    panel,
                    sum(v[2] for v in answers),
                    f"{sum(item['buffers'].values()):.2f}",
                    f"{item['seconds']:.2f}",
                )
            )
            for kind in (*b.old.s.KINDS, "all"):
                counts = stats[kind][0]
                right = [
                    (
                        a[3] and a[1].upper().strip() == p.answer,
                        u[3] and u[1].upper().strip() == p.answer,
                    )
                    for p, a, u in zip(qs, files[ref]["rows"], answers, strict=True)
                    if kind == "all" or p.kind == kind
                ]
                if sum(v for _, v in right) != counts[3]:
                    raise ValueError("Incorrect reply count")
                results.append(
                    row(
                        m,
                        panel,
                        kind,
                        counts[0],
                        counts[1],
                        counts[2],
                        counts[3],
                        *counts[7:],
                        sum(v and not u for u, v in right),
                        sum(u and not v for u, v in right),
                    )
                )
    if not results:
        return []
    return [
        "Affirmative counts replies that mean yes under the requested encoding. Letters requires both assignments under opposite instructions. Both adds word answers. Complete requires twelve correct answers per group. Each file is compared with its own uncut counterpart. Gains and losses count individual replies. An uncut reload matched every original reply.",
        "",
        *table(
            "File/Panel/Family/Asked/Valid/Affirmative/Right/Letters/Both/Complete/Gained/Lost",
            results,
            3,
        ),
        "For each of 192 matched changes of premise, the required answer reverses. Invalid counts pairs with at least one missing or malformed answer. Same counts unchanged valid answers. Right and Wrong count flips in the correct and opposite directions.",
        "",
        *table("File/Panel/Invalid/Same/Right/Wrong", contrasts, 2),
        "Correct reversals by answer format, each out of 64. Groups counts distinct problems with any correct reversal out of 32. Both directions requires all four answers under a fixed format when we reverse both the premise and the question, out of 96 problem and format combinations.",
        "",
        *table("File/Panel/Word/AB/BA/Groups/Both directions", directions, 2),
        "Free generation costs include reported buffers and elapsed time without startup.",
        "",
        *table("File/Panel/Tokens/MiB/Seconds", costs, 2),
    ]


def tools():
    b = trial.experiment().panel(q.TOOLS)
    if not b.marker(c.RESET, q.TOOLS).is_file():
        return []
    import dense_report
    import dense_route_audit as audit

    reader = b.stage().t
    reader.tool_checked(c.RESET)
    gold = dense_report.teacher()[1]
    files = {
        "padded": q.x.q.replay().stage().t.tool_checked("padded"),
        "pair": q.panel(q.TOOLS).stage().t.tool_checked("guard-quarter"),
    }
    files.update({m: reader.tool_checked(m) for m in d.ARMS})
    tests = []
    actions = []
    controls = {
        "padded": q.x.q.replay().marker("padded", q.TOOLS),
        "pair": q.panel(q.TOOLS).marker("guard-quarter", q.TOOLS),
    }
    for m, (scores, record) in files.items():
        ref = reference(m) if m in d.ARMS else m
        info = record["data"]
        src = controls[m] if m in controls else b.marker(m, q.TOOLS)
        reasons = audit.stages(src, scores)
        actions.append(row(m, *audit.counts(reasons, gold["search"])))
        for k in ("search", "reading"):
            tests.append(
                row(
                    m,
                    k,
                    len(gold[k]),
                    len(scores[k]),
                    *retained(files[ref][0][k], scores[k], gold[k]),
                    f"{sum(info['buffers'].values()):.2f}",
                    f"{sum(info[l]['seconds'] for l in ('first', 'second')):.2f}",
                )
            )
    return [
        "Solved counts all successes. Before and After count teacher successes shared with the corresponding full and cut files. Both requires the same case. Neither counts teacher successes missed by both files. Buffers and seconds cover both tasks combined. Reload reproduced all tool trajectories.",
        "",
        *table(
            "File/Task/Teacher/Solved/Before/After/Both/Gained/Lost/Neither/MiB/Seconds",
            tests,
            2,
        ),
        "Direct comparison of compact files on the same teacher successes. Gained and Lost are changes from the first file to the second. Both counts the same cases solved by both files.",
        "",
        *table(
            "First/Second/Task/Before/After/Both/Gained/Lost/Neither",
            [
                row(a, b, k, *retained(files[a][0][k], files[b][0][k], gold[k]))
                for a, b in combinations(d.ARMS, 2)
                for k in ("search", "reading")
            ],
            3,
        ),
        "First failure on each of the 188 teacher searches. The first four columns cover the opening request. Early means answering before a required lookup. Format includes malformed and unfinished openings.",
        "",
        *table(
            "File/Source/Key/Early/Format/Later/Extra/Invalid/Citation/Verdict/Success",
            actions,
            1,
        ),
    ]


def signals():
    if not native.READY.is_file():
        return []
    data = native.checked()
    drift = []
    signs = []
    for m in d.ARMS:
        for panel, vals in zip(native.PANELS, data[m]["drift"], strict=True):
            drift.append(row(m, panel, *(f"{v:.5f}" for v in vals)))
        if m in f.MODES:
            for panel, vals in zip(native.PANELS[:2], data[m]["signals"], strict=True):
                signs.append(row(m, panel, *vals))
    return [
        "[Native replay](ACTIVATIONS.md#does-the-smaller-network-still-supply-the-two-decision-signals) matched independent traces on the uncut file and restored them on reload. The residual errors compare each cut against the uncut file on singles and matched differences at the input to the layer 23 feed-forward network and after the last layer.",
        "",
        *table("File/Panel/Input/Input difference/Final/Final difference", drift, 2),
        "The protected pair left its own input unchanged. Kept compares each of two signs with the uncut model. Correct uses the known premise and instruction. Follow and Oppose compare the predicted product with the change in the answer margin caused by activating the protected pair. Ties count for neither. Each panel has 384 prompts.",
        "",
        *table(
            "File/Panel/Kept premise/Kept rule/Kept both/Correct premise/Correct rule/Correct both/Follow/Oppose",
            signs,
            2,
        ),
    ]


def report():
    if not d.READY.is_file() or not f.TEST.is_file():
        return []
    doc = d.checked(verify=True)
    refs = {m: d.original(m)[1] for m in d.ADAPTERS}
    refs.update(doc["refs"])
    sizes = [
        row(m, v["parameters"], v["bytes"], doc["changed"].get(m.split("-")[0], 0))
        for m, v in refs.items()
    ]
    local = []
    for subset, rows in (
        ("fit", [x["errors"] for x in f.checked()]),
        ("held", f.tested()),
    ):
        for i, m in enumerate(f.MODES):
            vals = [mean(v[i][j] for v in rows) for j in range(4)]
            local.append(row(m, subset, *(f"{v:.6f}" for v in (*vals, mean(vals)))))
    return [
        START
        + " [Protocol](ACTIVATIONS.md#can-surviving-packed-weights-reconstruct-a-removed-branch-at-228b). Padded and Pair are the original uncut controls. Pair activates the protected quarter edit. All six smaller files keep 19 of 33 groups in the first 23 layers. Cut leaves surviving blocks unchanged. Fit corrects existing output scales. Rotate assigns those corrections to other rows. The last column counts modified block scales.",
        "",
        *table("File/Parameters/Bytes/Changed", sizes, 1),
        "Mean relative squared error across 23 layers on the original inputs to each branch. Premise and Card measure changes between matched inputs. These estimates exclude accumulated errors from earlier cuts.",
        "",
        *table("File/Split/Prompt/Premise/History/Card/Mean", local, 2),
        *comparisons(),
        *tools(),
        *signals(),
    ]
