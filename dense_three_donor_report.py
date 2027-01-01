"""Independent effects of exchanging teacher states and of editing the compact weights."""

from statistics import StatisticsError, correlation, median

import dense_three_donor_trial as trial
import dense_three_threshold_report as control
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

engine = trial.stage()
fit = trial.fit
teacher = fit.teacher
TITLE = "**Can the teacher’s response to an internal swap guide four student rows?**"
ANCHOR = "can-the-teachers-response-to-an-internal-swap-guide-four-student-rows"


def milestones():
    yield teacher.READY
    yield fit.READY
    for panel in trial.PANELS:
        yield engine.marker(panel, fit.RESET)
    yield trial.fresh.REF


def stable_pairs(pre, post):
    if len(pre) % 2 or len(pre) != len(post):
        raise ValueError("Incomplete prompt pairs")
    return [
        i
        for i in range(0, len(pre), 2)
        if pre[i] * pre[i + 1] < 0
        and pre[i] * post[i] > 0
        and pre[i + 1] * post[i + 1] > 0
    ]


def flipped(pre, after, ids):
    return sum(pre[i] * after[i] < 0 and pre[i + 1] * after[i + 1] < 0 for i in ids)


def target_agreement(qs, scores):
    source = fit.transfer.votes(qs, scores, fit.transfer.OUTPUT)
    rows = []
    for name in teacher.ARMS[1:-1]:
        other = fit.transfer.votes(qs, scores, name)
        for kind in ("all", *teacher.data.panel.FAMILIES):
            keys = [
                (q.group, q.side)
                for q in qs
                if q.side and q.direction and kind in ("all", q.kind)
            ]
            x = [source[k] for k in keys]
            y = [other[k] for k in keys]
            products = [a * b for a, b in zip(x, y, strict=True)]
            try:
                r = f"{correlation(x, y):.4f}"
            except StatisticsError:
                r = "—"
            rows.append(
                row(
                    name,
                    kind,
                    len(x),
                    sum(z > 0 for z in products),
                    sum(z < 0 for z in products),
                    products.count(0),
                    r,
                )
            )
    return rows


def causal():
    qs = teacher.questions()
    scores = teacher.checked()
    pre = scores[teacher.NATIVE]
    post = scores[teacher.RESTORE]
    stable = stable_pairs(pre, post)
    ties = [sum(v == 0 for v in xs) for xs in (pre, post)]
    strict = sum(x * y < 0 for x, y in zip(pre, post, strict=True))
    signs = sum((x == 0) != (y == 0) for x, y in zip(pre, post, strict=True))
    rows = []
    for label in (*teacher.ARMS[1:-1], teacher.RESTORE):
        now = scores[label]
        rows.append(
            row(
                label,
                len(stable),
                flipped(pre, now, stable),
                sum(pre[i] * now[i] < 0 for j in stable for i in (j, j + 1)),
                sum(value == 0 for value in now),
                f"{median(abs(a - b) for a, b in zip(pre, now, strict=True)):.3f}",
            )
        )
    groups = []
    for fam in teacher.data.panel.FAMILIES:
        ids = [i for i in stable if qs[i].kind == fam]
        correct = sum((pre[i] > 0) == (qs[i].answer == "YES") for i in ids)
        groups.append(
            row(
                fam,
                48,
                len(ids),
                correct,
                *(flipped(pre, scores[k], ids) for k in teacher.ARMS[1:-1]),
            )
        )
    return [
        TITLE
        + f" [Protocol](ACTIVATIONS.md#{ANCHOR}). Calibration only. Compare YES against NO on the first token of 384 prompts from 32 problems. The original and replay had {ties[0]} and {ties[1]} exact ties. There were {strict} strict reversals and {signs} transitions between a tie and a strict preference on replay.",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        f"Of 192 pairs, {len(stable)} gave strictly opposite preferences that also survived replay. Both requires both sides of such a pair to reverse. Individual counts reversals on the {2 * len(stable)} prompts in those pairs. Ties and median absolute movement in log odds cover all 384 prompts. Permuted shuffles the coordinates of the block 65 change without changing its length.",
        "",
        *table("Block/Stable pairs/Both/Individual/Ties/Median movement", rows, 1),
        "Correct counts stable opposing pairs where both original preferences were correct. Blocks are numbered from zero. The score is a first-token preference, not an independent solution.",
        "",
        *table("Family/Pairs/Stable/Correct/21/43/65/87/Permuted", groups, 1),
        "Do state swaps supply a different training target from the original output margins? Pool the two instructions and count only one orientation of each matched contrast. These 96 views share 32 underlying problems. Equal and Opposite count strict signs. Tie means at least one target was zero. Correlation is Pearson’s r on these signed values.",
        "",
        *table(
            "Block/Family/Views/Equal/Opposite/Tie/Correlation",
            target_agreement(qs, scores),
            2,
        ),
    ]


def training():
    if not fit.READY.exists():
        return []
    doc = fit.checked()
    rows = []
    for arm in fit.EDITS:
        n, *metrics = doc["fit"][arm]
        rows.append(row(arm, n, *(f"{v:.6f}" for v in metrics)))
    return [
        f"Four existing up rows at layer 13. Output uses paired teacher preferences. Donor uses the effect at block 65. Reversed changes the sign on half the training problems. Free removes the constraint on tool inputs. The other three fits project the update away from the {doc['rank']} dimensions spanned by 1,128 independent training prefixes. Self uses the earlier four-row change with the stronger output vector.",
        "",
        "Calibration only. Agreement counts how often the mean up value has the sign of its assigned target on 1,152 prompts. Error is the root mean square deviation from that target. Norm is the size of the update and Rounding is its largest relative error on reload. Guard and Max measure root mean square and maximum absolute changes of the four up values on the protected prefixes after reload. Signal is the final scalar’s root mean square.",
        "",
        *table("File/Agreement/Error/Norm/Rounding/Guard/Max/Signal", rows, 1),
    ]


def reader():
    z = isolated(control)
    z.trial, z.gain = engine, engine.gain
    return z


def independent():
    panel = trial.FRESH
    if not engine.marker(panel, fit.RESET).exists():
        return []
    engine.checked(panel, fit.RESET)
    report = reader()
    questions = trial.fresh.questions()
    bridge = report.offset.p.direct.score.bridge
    observations = {}
    if trial.fresh.REF.is_file():
        rows = trial.fresh.reference().checked()["rows"]
        observations[control.REF] = [
            [
                q.uid,
                text.strip() if done else "",
                n,
                done,
                trial.control.logic.panel.t.DIRECT,
            ]
            for q, (_, text, n, done) in zip(questions, rows, strict=True)
        ]
    costs = []
    for arm in trial.ORDER[:-1]:
        replies, _, sec, rss = engine.checked(panel, arm)
        costs.append(report.cost(panel, arm, sec, rss, len(questions)))
        observations[arm] = bridge.decode(questions, replies)
    performance, retention, domains, comparison = [], [], [], []
    hits = {}
    for arm, answers in observations.items():
        stats, hit = bridge.scoring.score(
            questions, answers, trial.control.logic.panel.FAMILIES
        )
        hits[arm] = hit
        views = report.offset.p.direct.score.counts(hit["both"])
        performance.append(row(arm, stats[1], stats[2], stats[3], stats[5], *views[:4]))
        if arm == control.REF or control.REF not in hits:
            continue
        target = hits[control.REF]
        for key in ("answer", "reversal", "both"):
            retention.append(
                report.relative(arm, key, hit[key], hits[fit.BASE][key], target[key])
            )
        for family in trial.control.logic.panel.FAMILIES:
            scope = {k for k in target["both"] if k[0].split("-")[2] == family}
            domains.append(
                report.relative(arm, family, hit["both"], hits[fit.BASE]["both"], scope)
            )
    lines = [
        "Independent draw with longer identifiers and new wording. All students answered 1,152 questions one at a time with the same 24-token limit. Restoring the original reproduced all its replies and signals. Four counts complete sets and All requires success on all three presentations with the same code.",
        "",
        *table(
            "File/Valid/Correct/Reversals/Four/Familiar/Words/Structure/All",
            performance,
            1,
        ),
        *report.cost_table(costs),
    ]
    if retention:
        teacher_sets = hits[control.REF]["both"]
        donor = hits[fit.transfer.SWAP]["both"] & teacher_sets
        for arm in trial.ORDER[:-1]:
            if arm == fit.transfer.SWAP:
                continue
            before = hits[arm]["both"] & teacher_sets
            comparison.append(
                row(
                    arm,
                    len(donor - before),
                    len(before - donor),
                    *control.score.blocks(questions, before, donor),
                )
            )
        lines.extend(
            [
                "Teacher successes retained relative to Matched. Both requires all four answers.",
                "",
                *table("File/Unit/Teacher/Kept/Missed/Gained/Lost", retention, 2),
                *table("File/Family/Teacher/Kept/Missed/Gained/Lost", domains, 2),
                "Donor compared to each file on complete teacher sets. Better, Equal and Worse count underlying problems. Min and Max count the smallest and largest changes on one problem.",
                "",
                *table(
                    "Comparator/Gained/Lost/Better/Equal/Worse/Min/Max", comparison, 1
                ),
            ]
        )
    return lines


def report():
    if not teacher.READY.exists():
        return []
    z = reader()
    if engine.marker(trial.TOOLS, fit.RESET).exists():
        a = engine.sessions().checked(trial.SELF)
        b = trial.control.sessions().checked(trial.control.gain.RESCALE)
        if a[:2] != b[:2] or a[4] != b[4]:
            raise ValueError("Unstable self-distillation control")
    return [*causal(), *training(), *independent(), *z.cross(), *z.tools()]
