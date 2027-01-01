"""Score independently generated decisions after installing the layer 13 reader."""

import dense_scale_transfer_report as scoring
import dense_three_trial as t
from dense_channel_report import table
from followups import row

w = t.w
TITLE = "**Can four channels implement the three-factor reader?**"


def milestones():
    yield w.READY
    for mode in t.MODES:
        yield t.marker(mode, w.RESET)


def generated(mode):
    if not t.marker(mode, w.RESET).is_file():
        return []
    t.checked(mode, w.RESET)
    records = {name: t.checked(mode, name) for name in w.ORDER[:-1]}
    rows = []
    for label, draw in t.r.DRAWS.items():
        teacher = draw.study().teacher()
        qs = teacher.s.study()[t.r.tr.s.TEST]
        ref = teacher.checked(t.r.tr.s.TEST)["rows"]

        def measure(items, qs=qs):
            return scoring.score(qs, items, t.r.v.t.KINDS)[1]

        goal = measure(ref)
        scores = {name: measure(doc[label]["rows"]) for name, doc in records.items()}
        for name, score in {"teacher": goal, **scores}.items():
            held = [len(score[k] & goal[k]) for k in scoring.UNITS]
            z = scores[w.PAD]["both"] & goal["both"]
            s = score["both"] & goal["both"]
            cost = (
                ["", ""]
                if name == "teacher"
                else [
                    f"{records[name][label]['seconds']:.1f}",
                    f"{sum(records[name]['buffers'].values()):.1f}",
                ]
            )
            change = ["", ""] if name == "teacher" else [len(s - z), len(z - s)]
            rows.append(row(label, name, *held, *change, *cost))
    return [
        f"Independent generation in {mode} mode. Answers, premise reversals, complete sets of four and complete problems across all twelve versions count successes shared with the teacher. Gains and losses compare complete sets with Pad. Seconds measures timed decoding on each draw. Buffers sums reported model, adapter, KV and compute allocations in MiB. Original decisions repeated after restoration.",
        "",
        *table(
            "Draw/File/Answer/Reversal/Four/Twelve/Gain/Loss/Seconds/Buffers", rows, 2
        ),
    ]


def tools():
    if not t.marker(t.TOOLS, w.RESET).is_file():
        return []
    t.checked(t.TOOLS, w.RESET)
    teacher = t.serving.source.previous.mm.entry.dense_report.teacher()[1]
    hits = {}
    for name in w.ORDER[:-1]:
        data = t.checked(t.TOOLS, name)
        doc = {"config": t.plan(name), "data": data, "digest": t.digest(data)}
        scores = t.serving.live.groups(doc, doc["config"])
        hits[name] = [scores[k] & teacher[k] for k in ("search", "reading")]
    rows = []
    for name, results in hits.items():
        stats = [
            v
            for z, h in zip(hits[w.PAD], results, strict=True)
            for v in (len(h), len(h - z), len(z - h))
        ]
        rows.append(row(name, *stats))
    return [
        "Autonomous tools, cached batches. Gains and losses on the teacher's successes are relative to Pad. Restoring the original repeated its actions.",
        "",
        *table("File/Search of 188/Gain/Loss/Read of 48/Gain/Loss", rows, 1),
    ]


def report():
    if not w.READY.is_file():
        return []
    d = w.checked()
    ref = d["refs"][w.THREE]
    old = w.base()[1]
    rows = [row(k, f"{x:.6f}", n, f"{y:.8f}") for k, (x, n, y) in d["metrics"].items()]
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-four-channels-implement-the-three-factor-reader). "
        + f"Each rebuilt file has {ref['parameters']:,} parameters and {ref['bytes']:,} bytes. That adds {ref['parameters'] - old['parameters']:,} parameters and {ref['bytes'] - old['bytes']:,} bytes to Joint 14. Pad tests the adapter layout alone. Mute disables the four channel outputs. Reverse changes only the sign of the intended three-factor write.",
        "",
        "Training calculations with serialized factors. Error is the residual difference norm divided by the target norm. Sign checks agreement with the intended calculation on 288 training prompts. Guard is the ratio of the RMS write on evidence endings to the target RMS write on training prompts. These are estimates using saved inputs before rounding in the inference engine.",
        "",
        *table("File/Error/Sign of 288/Guard", rows, 1),
        *generated(t.DIRECT),
        *tools(),
        *generated(t.LONG),
    ]
