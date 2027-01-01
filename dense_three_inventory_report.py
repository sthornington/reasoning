"""Measure arithmetic decisions jointly across matched distractor counts."""

import dense_three_bridge_report as bridge
import dense_three_inventory as x
from dense_channel_report import table
from followups import row

b, c, s, t = x.b, x.c, x.s, x.t
score = bridge.scoring.score
TITLE = "**Can the student subtract when comparing the shelves would fail?**"


def milestones():
    yield x.marker(b.RESET)
    yield x.study().teacher().marker(s.TEST)


def joint(groups):
    """Intersect successes by problem and code across the five matched versions."""
    m = {k: set() for k in x.KINDS}
    for group, code in groups:
        prefix, kind, i = group.split("-")
        if (
            prefix != "shelf"
            or kind not in m
            or code not in s.CODES
            or i not in map(str, range(8))
        ):
            raise ValueError("Changed inventory group")
        m[kind].add((i, code))
    return {
        **m,
        "start": m["start_low"] & m["start_high"],
        "remove": m["remove_low"] & m["remove_high"],
        "all": set.intersection(*m.values()),
    }


def irrelevant(qs, rows):
    """Change the unused shelf from low to high with all other details fixed."""
    seen = {}
    for q, (uid, text, _, done, _) in zip(qs, rows, strict=True):
        if uid != q.uid:
            raise ValueError("Mismatched inventory prompt")
        if q.kind == "linked":
            continue
        task, level = q.kind.split("_")
        tag = (task, q.group.rsplit("-", 1)[1], q.side, q.direction, q.code)
        value = bridge.scoring.response(q, text) if done else 0
        if level in seen.setdefault(tag, {}):
            raise ValueError("Repeated shelf level")
        # The positive sign always means the inferred total meets the limit.
        seen[tag][level] = value * (2 * q.direction - 1)
    if len(seen) != 192 or any(set(v) != {"low", "high"} for v in seen.values()):
        raise ValueError("Incomplete distractor pairs")
    out = {}
    for key in ("start", "remove"):
        pairs = [(v["low"], v["high"]) for tag, v in seen.items() if tag[0] == key]
        if len(pairs) != 96:
            raise ValueError("Wrong inventory pair count")
        out[key] = [
            sum(a == p and b == q for a, b in pairs) for p, q in ((1, -1), (-1, 1))
        ]
        out[key].extend(
            [sum(a == b != 0 for a, b in pairs), sum(a * b == 0 for a, b in pairs)]
        )
    return out


def report():
    if not x.marker(b.RESET).exists():
        return []
    x.checked(b.RESET)
    qs = x.questions()
    wide = x.study().student().checked(t.REF, t.DIRECT)
    data = {"2.98B cached": wide["rows"]}
    costs = []
    for key in x.ORDER[:-1]:
        items, seconds, rss = x.checked(key)
        data[key] = bridge.decode(qs, items)
        gpu, total = bridge.memory(
            x.marker(key).with_suffix(".log").read_text(errors="replace")
        )
        n = x.N + len(b.d.source.repeats(x.N))
        costs.append(
            row(
                key,
                f"{1000 * seconds / n:.2f}",
                f"{rss:.1f}",
                f"{gpu:.2f}",
                f"{total:.2f}",
            )
        )
    teacher = x.study().teacher()
    if teacher.marker(s.TEST).exists():
        data["120B"] = teacher.checked(s.TEST)["rows"]
    totals, versions, shares, changes = [], [], [], []
    results = {}
    changes_only = []
    for key, answers in data.items():
        changes_only.extend(row(key, k, *v) for k, v in irrelevant(qs, answers).items())
        counts, scores = score(qs, answers, x.KINDS)
        totals.append(row(key, counts[1], counts[2], counts[3], counts[5], counts[6]))
        results[key] = joint(scores["both"])
        versions.append(row(key, *(len(z) for z in results[key].values())))
    if "120B" in results:
        goal = results["120B"]
        for key, method in results.items():
            shares.append(row(key, *(len(method[k] & goal[k]) for k in goal)))
            if key not in ("120B", c.BOTH):
                for k in ("remove", "all"):
                    old, new = method[k] & goal[k], results[c.BOTH][k] & goal[k]
                    changes.append(
                        row(key, k, len(new - old), len(old - new), len(goal[k] - new))
                    )
    head = "File/Linked/Start low/Start high/Remove low/Remove high/Start pair/Remove pair/All"
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-student-subtract-when-comparing-the-shelves-would-fail). "
        "Eight independent problems have five versions each. Students use 24 tokens. The 120B comparison uses 768. The larger student uses a cached server.",
        "",
        *table("File/Valid/Correct/Reversals/Four/Twelve", totals, 1),
        "Each column counts up to 24 combinations of problem and code with every premise and instruction correct. Pairs require success for both irrelevant counts. All requires all five versions. The primary result is Remove pair.",
        "",
        *table(head, versions, 1),
        "Exploratory comparison after seeing the primary result. Raise only the irrelevant shelf count. Down means the student switches from inferring that the target meets the threshold to inferring that it falls short. Up is the reverse. Each row has 96 matched pairs. Invalid covers pairs missing either answer.",
        "",
        *table(
            "File/Changed operand in the task/Down/Up/Same/Invalid", changes_only, 2
        ),
        "Single-request costs. Peak resident memory and registered buffers are in MiB.",
        "",
        *table("File/ms per request/Peak RSS/GPU buffers/All buffers", costs, 1),
        *(
            [
                "Teacher successes retained. Gains and losses compare the combined edit with each reference on the teacher's successes. Missed counts all remaining teacher successes lost by the combined edit.",
                "",
                *table(head, shares, 1),
                *table("Reference/Set/Gained/Lost/Missed", changes, 2),
            ]
            if shares
            else []
        ),
    ]
