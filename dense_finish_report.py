"""Aggregate decision effects on matched records, frozen edits and full deployments."""

from itertools import product
from statistics import mean

import dense_finish_trial as trial
import dense_quiet_report as prior
from followups import row

p, u, a, e = trial.p, trial.u, trial.a, trial.edit


def interval(values):
    if len(values) != 6:
        raise ValueError("Incomplete family")
    # All 6**6 ordered bootstrap samples, each resampling families as a unit.
    xs = sorted(sum(x) / 6 for x in product(values, repeat=6))
    n = len(xs) // 40
    return xs[n], xs[-n - 1]


def performance(scores, split):
    predicted = [int(x[4]) for x in p.validate(scores)]
    labels = [p.n.TOKENS[z["gold"]] for z in u.rows(split)]
    answers = {p.n.TOKENS[k] for k in ("YES", "NO")}
    sufficient = [i for i, y in enumerate(labels) if y in answers]
    if sufficient != [i for i in range(u.N) if i % 4 in (0, 3)]:
        raise ValueError("Mismatched evidence")
    hits = {j for j, y in enumerate(labels) if predicted[j] == y}
    return (
        sum(predicted[i] in answers for i in sufficient),
        len(hits.intersection(sufficient)),
        len(hits.difference(sufficient)),
        len(hits),
        sum(set(range(i, i + 8)) <= hits for i in range(0, u.N, 8)),
    )


def movement(after, before):
    delta = [
        x - y for x, y in zip(p.contrasts(after), p.contrasts(before), strict=True)
    ]
    return (
        f"{mean(delta):+.4f}",
        *(f"{x:+.4f}" for x in interval(delta)),
        sum(x > 0 for x in delta),
    )


def details(k, split, doc, chosen):
    rows = []
    sites = dict(zip(chosen, e.ARMS[:3], strict=True))
    for name, scores in doc.items():
        pos = "–" if name in (p.FULL, p.EDIT) else name
        label = name if pos == "–" else sites.get(int(name), "other")
        rows.append(
            row(
                split,
                k,
                label,
                pos,
                f"{mean(p.contrasts(scores)):.4f}",
                *movement(scores, doc[p.EDIT]),
                *performance(scores, split),
            )
        )
    return rows


def margins(scores):
    vals = [max(z[:2]) - max(z[2:4]) for z in p.validate(scores)]
    matched, missing = [
        mean(v for i, v in enumerate(vals) if (i % 4 in (0, 3)) == ok)
        for ok in (True, False)
    ]
    if abs((matched - missing) - mean(p.contrasts(scores))) > 1e-6:
        raise ValueError("Incomplete interaction")
    return matched, missing


def shift(k, arm, scores, base):
    x, y = margins(scores)
    b, c = margins(base)
    return row(
        k,
        arm,
        *(
            f"{z:+.4f}"
            for z in (x, y, x - b, y - c, (x + y - b - c) / 2, x - y - b + c)
        ),
    )


def paired(k, method, high, weak, low):
    return [
        row(k, method, control, *movement(high, scores))
        for control, scores in ((e.WEAK, weak), (e.LOW, low))
    ]


def relative(rows):
    if not rows:
        return []
    return [
        "How much larger was the high site's change in discrimination than each control's? Differences use the same six replication families. Positive counts the families where the high site won. An interval spanning zero leaves the ordering unresolved.",
        "",
        "| Layout | Method | Control | Difference | Lower | Upper | Positive /6 |",
        "|---|---|---|" + "---:|" * 4,
        *rows,
        "",
    ]


def measure(layouts, selected):
    data, offsets, differences = [], [], []
    for k in layouts:
        orig = p.checked(k, u.REPEAT)
        edits = e.checked(k)
        differences.extend(
            paired(k, "file", *(edits[arm]["scores"] for arm in e.ARMS[:3]))
        )
        for key in (p.FULL, p.EDIT):
            offsets.append(shift(k, key, orig[key], orig[p.EDIT]))
        for arm, site in zip(e.ARMS, (*selected, selected[0]), strict=True):
            scores = edits[arm]["scores"]
            base = orig[p.FULL if arm == e.BACK else p.EDIT]
            offsets.append(shift(k, arm, scores, base))
            reference = "–" if arm == e.BACK else f"{mean(p.effects(orig)[site]):+.4f}"
            data.append(
                row(
                    k,
                    arm,
                    site,
                    e.f.rank(k, site) * a.sizes(k),
                    reference,
                    *movement(scores, base),
                    *performance(scores, u.REPEAT),
                )
            )
    if not data:
        return []
    return [
        "### Did restoring one input factor reproduce the activation effect?",
        "",
        "High, Weak and Low start with Dual and restore only the input rows at the indicated layer. Reverse starts from Original and imports the high site's Dual rows. Parameters counts the entries in the exchanged matrix. Output factors, rank and file size stay fixed. All exports were read back and the inverse swap reproduced the source file. Reopening the endpoints reproduced their recorded scores.",
        "",
        "Patch is the effect of the earlier activation replacement. File is the change in the same interaction from reloading the edited file alone. Reverse has no matching activation replacement. All rows use the replication histories. These are decisions at the next token.",
        "",
        "| Layout | File | Layer | Parameters | Patch | File effect | Lower | Upper | Positive /6 | Answer /24 | Verdict /24 | Web /24 | Correct /48 | Families /6 |",
        "|---|---|" + "---:|" * 12,
        *data,
        "",
        "### Did the edit improve discrimination or simply encourage answering?",
        "",
        "A positive margin favors answering over fetching. Match means the available measurement applies. Missing means another lookup is required. Changes use Dual as reference except for Reverse, which uses Original. The common shift is the average of the two changes. Their difference is the change in discrimination. This is an exploratory breakdown on the same six replication families.",
        "",
        "| Layout | File | Match | Missing | Change on match | Change on missing | Common shift | Discrimination |",
        "|---|---|" + "---:|" * 6,
        *offsets,
        "",
        *relative(differences),
    ]


def report(teachers):
    if not p.path(a.WIDE, u.FIND).exists():
        return []
    chosen = p.frozen()
    differences = []
    rows = details(a.WIDE, u.FIND, p.checked(a.WIDE, u.FIND), chosen)
    for k in a.LAYOUTS:
        if p.path(k, u.REPEAT).exists():
            doc = p.checked(k, u.REPEAT)
            rows.extend(details(k, u.REPEAT, doc, chosen))
            differences.extend(paired(k, "patch", *(doc[str(j)] for j in chosen)))
    complete = [k for k in a.LAYOUTS if e.marker(k).exists()]
    deploy = []
    for mode in (trial.v.TOOLS, trial.v.THINK):
        layouts = [k for k in complete if trial.study.marker(k, e.HIGH, mode).exists()]
        if layouts:
            deploy += prior.comparisons(layouts, mode, teachers, exchange=trial)
    return [
        "### When should the model stop searching?",
        "",
        "The [crossed card test](ACTIVATIONS.md#does-the-adapter-know-when-it-has-enough-evidence) varies whether a measurement already on screen applies to the card just retrieved. Each family has two possible card months, two possible observations and two opposite questions. Discovery and replication each use six families. The combinations are new. The archives and task format are familiar.",
        "",
        "Original and Dual are unpatched endpoints. Other rows replace the adapter activations at one layer of Dual with the original model's activations on the identical prompt. Earlier states had to match. Self replacement, all-layer replacement and rollback reproduced the expected residuals and logits.",
        "",
        f"The chosen layers were {chosen[0]} for the largest improvement, {chosen[1]} for the smallest absolute change among the rest and {chosen[2]} for the lowest remaining change. Discovery determined the selection. Judge the prediction on replication.",
        "",
        "Interaction is the difference in stopping margin between matches and mismatches. Margin compares the strongest verdict logit to the strongest tool logit. Change is relative to Dual. Lower and Upper give the middle 95% of all 46,656 bootstrap resamples of six families. Positive counts families with a positive change. Six families give limited precision and the layouts share these prompts.",
        "",
        "Answer counts a verdict when enough evidence was present. Verdict requires the right polarity. Web requires the correct action when a new measurement was needed. Correct sums Verdict and Web. Families requires eight correct tokens. The top token competes against the full vocabulary. It cannot verify citations or the requested month.",
        "",
        "| Split | Layout | Role | Layer | Interaction | Change | Lower | Upper | Positive /6 | Answer /24 | Verdict /24 | Web /24 | Correct /48 | Families /6 |",
        "|---|---|---|---|" + "---:|" * 10,
        *rows,
        "",
        *relative(differences),
        *measure(complete, chosen),
        *deploy,
    ]
