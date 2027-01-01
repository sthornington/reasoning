"""Map instruction-only behavior and evidence sensitivity without fitting on the panel."""

from collections import Counter, defaultdict
from itertools import product

import dense_three_direct_report as direct
from dense_channel_report import table
from followups import row

TITLE = "**Does the model follow the instruction while ignoring the changed premise?**"
TYPES = ("right", "inverse", "constant", "premise", "rule", "mixed", "invalid")
panel = direct.panel


def milestones():
    yield from direct.milestones()


def classify(values):
    """Truth table in (premise, rule) order, with YES coded +1."""
    a, b, c, d = values
    if not set(values) <= {0, 1, -1}:
        raise ValueError("Invalid answer sign")
    if 0 in values:
        return "invalid"
    if a == d == -b == -c:
        return "right" if a == 1 else "inverse"
    if a == b == c == d:
        return "constant"
    if a == b == -c == -d:
        return "premise"
    if a == c == -b == -d:
        return "rule"
    return "mixed"


def indices(qs):
    out = defaultdict(dict)
    for i, q in enumerate(qs):
        tag, view, kind, num = q.group.split("-")
        k = q.side, q.direction
        cells = out[q.group, q.code]
        if (
            tag != "repeat"
            or view not in panel.VIEWS
            or kind != q.kind
            or kind not in panel.FAMILIES
            or int(num) not in range(8)
            or k in cells
            or q.answer != panel.s.CODES[q.code][int(q.side != q.direction)]
        ):
            raise ValueError("Unmatched logic condition")
        cells[k] = i
    keys = list(product((0, 1), repeat=2))
    if len(qs) != panel.N or any(set(cells) != set(keys) for cells in out.values()):
        raise ValueError("Incomplete logic panel")
    return {tag: tuple(cells[k] for k in keys) for tag, cells in out.items()}


def profile(qs, answers):
    _, hits = direct.score.bridge.scoring.score(qs, answers, panel.FAMILIES)
    signs = [
        direct.score.bridge.scoring.response(q, text) if done else 0
        for q, (_, text, _, done, _) in zip(qs, answers, strict=True)
    ]
    styles = {
        k: classify(tuple(signs[i] for i in ids)) for k, ids in indices(qs).items()
    }
    if {k for k, v in styles.items() if v == "right"} != hits["both"]:
        raise ValueError("Different four-answer scoring")
    return styles


def totals(data, keys, view=None, kind=None):
    eligible = [
        data[k]
        for k in keys
        if (view is None or k[0].split("-")[1] == view)
        and (kind is None or k[0].split("-")[2] == kind)
    ]
    counts = Counter(eligible)
    return [len(eligible), *(counts[t] for t in TYPES)]


def report():
    if not direct.run.DEST.is_file():
        return []
    qs = panel.stage().questions()
    models = {name: profile(qs, answers) for name, answers in direct.responses(qs)}
    teacher = models[direct.TEACHER]
    success = {k for k, v in teacher.items() if v == "right"}
    title = "Model/View/Sets/Right/Inverse/Constant/Premise/Rule/Mixed/Invalid"
    whole, subset, by_family = [], [], []
    for name, data in models.items():
        for view in (None, *panel.VIEWS):
            whole.append(row(name, view or "all", *totals(data, teacher, view)))
            if name != direct.TEACHER:
                subset.append(row(name, view or "all", *totals(data, success, view)))
        if name != direct.TEACHER:
            for kind in panel.FAMILIES:
                by_family.append(row(name, kind, *totals(data, success, kind=kind)))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-the-model-follow-the-instruction-while-ignoring-the-changed-premise). Decode meaning under each answer convention before classifying each group of four. Right and Inverse change with both the premise and the instruction. Constant never changes. Premise and Rule change only with the named factor, in either direction. Mixed splits three answers to one. Invalid takes priority if any reply is incomplete or cannot be parsed. These are output patterns, not claims about internal mechanisms.",
        "",
        '<a id="does-the-model-follow-the-instruction-while-ignoring-the-changed-premise"></a>',
        "",
        *table(title, whole, 2),
        "The same comparison restricted to complete sets solved by the 120B direct teacher. Each underlying problem contributes up to nine sets.",
        "",
        *table(title, subset, 2),
        *table(title.replace("/View/", "/Family/"), by_family, 2),
    ]
