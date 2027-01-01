"""Score complete sequences from an autonomous, single-model residual connection."""

import re

import dense_scale_lookup_steps as steps
import dense_scale_transfer_report as scoring
import dense_three_bridge as b
import dense_three_bridge_tools as actions
import dense_three_width as width
from dense_channel_report import table
from followups import row

t = b.t
TITLE = "**Can a single model deliver its own layer 13 signal at the output?**"


def milestones():
    yield b.READY
    yield actions.marker(b.RESET)
    yield width.marker(b.RESET)
    for panel in (b.DEV, b.FRESH):
        yield b.marker(panel, b.RESET)


def decode(qs, items):
    if len(qs) != len(items):
        raise ValueError("Mismatched prefixes")
    return [
        [q.uid, text.strip() if tok[-1] == 2 else "", len(tok), tok[-1] == 2, t.DIRECT]
        for q, (tok, text) in zip(qs, items, strict=True)
    ]


def score(qs, rows, teacher):
    counts, hit = scoring.score(qs, rows, t.KINDS)
    if teacher is not None:
        hit = {k: v & teacher[k] for k, v in hit.items()}
    return counts[1], sum(not v[3] for v in rows), hit


def panels(panel):
    if panel == b.DEV:
        for name, draw in b.g.w.r.DRAWS.items():
            yield name, b.g.s.opening.draw(name), draw.study().teacher()
    else:
        yield "new", b.confirm.questions(), b.confirm.study().teacher()


def memory(text):
    buffers = {}
    for device, group, mb in re.findall(
        r"\b(CUDA0|CPU_Mapped|CUDA_Host)\s+(model|KV|compute|LoRA|output)\s+buffer size =\s*([0-9.]+) MiB",
        text,
    ):
        # The runtime reserves the same compute buffer again on adapter load.
        key = device, group
        buffers[key] = max(buffers.get(key, 0), float(mb))
    expected = {("CUDA0", g) for g in ("model", "KV", "compute", "LoRA")}
    if (
        set(buffers)
        != (
            expected
            | {
                ("CPU_Mapped", "model"),
                ("CUDA_Host", "output"),
                ("CUDA_Host", "compute"),
            }
        )
        or not min(buffers.values()) > 0
    ):
        raise ValueError("Missing inference buffers")
    return sum(buffers[k] for k in expected), sum(buffers.values())


def study(panel, raw=False):
    if not b.marker(panel, b.RESET).exists():
        return []
    b.checked(panel, b.RESET)
    data = {k: b.checked(panel, k) for k in b.names(panel)[:-1]}
    rows, changes, cost, families = [], [], [], []
    measured = not raw and all(
        ref.marker(t.s.TEST).exists() for _, _, ref in panels(panel)
    )
    if panel == b.FRESH and not raw and not measured:
        return []
    if panel == b.DEV and not measured:
        raise ValueError("Missing earlier teacher runs")
    for k, (items, sec, rss) in data.items():
        n = len(items) + len(b.d.source.repeats(len(items)))
        gpu, total = memory(
            b.marker(panel, k).with_suffix(".log").read_text(errors="replace")
        )
        cost.append(
            row(
                k,
                b.SCALES[k],
                n,
                f"{sec:.2f}",
                f"{1000 * sec / n:.2f}",
                f"{rss:.1f}",
                f"{gpu:.2f}",
                f"{total:.2f}",
            )
        )
    offset = 0
    for name, qs, ref in panels(panel):
        groups = [sorted({q.group for q in qs if q.kind == kind}) for kind in t.KINDS]
        if list(map(len, groups)) != [8] * 4:
            raise ValueError("Unexpected families")
        goal = None
        if measured:
            goal = scoring.score(qs, ref.checked(t.s.TEST)["rows"], t.KINDS)[1]
            rows.append(
                row(name, "teacher", "", "", *(len(goal[k]) for k in scoring.UNITS))
            )
        outcomes = {}
        for key, (items, _, _) in data.items():
            answers = decode(qs, items[offset : offset + len(qs)])
            valid, cutoff, hit = score(qs, answers, goal)
            outcomes[key] = hit
            families.append(
                row(
                    name,
                    key,
                    *(
                        sum(item[0] in group for item in hit["both"])
                        for group in groups
                    ),
                )
            )
            rows.append(
                row(name, key, valid, cutoff, *(len(hit[k]) for k in scoring.UNITS))
            )
        offset += len(qs)
        for edit, opposite in ((b.MAIN, b.NEG), (b.HIGH, b.LOW)):
            if edit not in outcomes:
                continue
            for base in (b.PAD, b.MID, opposite):
                for unit in scoring.UNITS[:3]:
                    left = outcomes[base][unit]
                    right = outcomes[edit][unit]
                    grouped = b.g.m.grouped
                    bounds = grouped.describe(
                        grouped.change(groups, left, right, left | right)
                    )
                    changes.append(
                        row(
                            name,
                            edit,
                            base,
                            "four" if unit == "both" else unit,
                            len(right - left),
                            len(left - right),
                            *bounds[-3:],
                        )
                    )
    if any(len(items) != offset for items, _, _ in data.values()):
        raise ValueError("Unused generated replies")
    basis = (
        "Counts retain correct teacher replies."
        if measured
        else "These are raw correct counts against the task key."
    )
    return [
        f"Independent {panel} replies, 24 tokens per request. {basis} Valid includes only complete replies with an allowed label. Each panel has 384 prompts, 192 premise changes, 96 sets of four and 32 sets of twelve. Midpoint and Pad both use a zero connection. Reopening Pad reproduced its sequences exactly.",
        "",
        *table("Panel/File/Valid/Cutoff/Answer/Reversal/Four/Twelve", rows, 2),
        "Complete sets of four by task family. Each panel includes 24 sets per family.",
        "",
        *table("Panel/File/" + "/".join(t.KINDS), families, 2),
        "Gains and losses on the same measure. The 95% range resamples underlying problems within task families.",
        "",
        *table("Panel/Edit/Reference/Measure/Gained/Lost/Net/Low/High", changes, 4),
        "Elapsed generation time includes repeated requests and local input and output. RSS is peak host process memory including mapped pages. GPU and All are separate totals of the reported inference buffers, in MiB. All includes mapped and host buffers. These figures overlap in memory and should not be added.",
        "",
        *table(
            "File/Scale/Requests/Seconds/Ms per request/Peak RSS MiB/GPU/All", cost, 1
        ),
    ]


def tools():
    if not actions.marker(b.RESET).exists():
        return []
    actions.checked(b.RESET)
    teacher = actions.s.source.previous.mm.entry.dense_report.teacher()[1]
    rows = []
    outcomes = {}
    retained = {}
    for name in actions.ORDER[:-1]:
        scores, seq, doc, sec, _ = actions.checked(name)
        retained[name] = [scores[k] & teacher[k] for k in ("search", "reading")]
        values = [
            v
            for a, base in zip(retained[name], retained[b.PAD], strict=True)
            for v in (len(a), len(a - base), len(base - a))
        ]
        outcomes[name] = steps.stages(seq, doc, teacher["search"], retained[name][0])
        rows.append(row(name, *values, f"{sec:.2f}"))
    return [
        "**Does the new connection preserve independent tool use?** [Protocol](ACTIVATIONS.md#does-the-new-connection-preserve-independent-tool-use). Single requests with simulated MCP evidence. Gains and losses compare against Pad on the teacher's successes. Restoring Pad repeated all actions and token histories. Timing includes repeated requests and excludes server or model startup.",
        "",
        *table(
            "File/Search of 188/Gained/Lost/Reading of 48/Gained/Lost/Seconds", rows, 1
        ),
        *steps.report(outcomes, b.PAD),
    ]


def size_controls():
    if not width.marker(b.RESET).is_file():
        return []
    width.checked(b.RESET)
    qs = b.confirm.questions()
    rows = []
    controls = (*width.ORDER[:-1], b.MAIN)
    teacher = b.confirm.study().teacher()
    goal = None
    if teacher.marker(t.s.TEST).exists():
        goal = scoring.score(qs, teacher.checked(t.s.TEST)["rows"], t.KINDS)[1]
    shared = []
    if goal:
        shared.append(row("120B", *(len(goal[k]) for k in scoring.UNITS)))
    for name in controls:
        if name == b.MAIN:
            raw, sec, rss = b.checked(b.FRESH, name)
            ref = b.checked_files()
            label = "Connected"
        else:
            raw, sec, rss = width.checked(name)
            ref = width.weights(name)[1]
            label = "Pad"
            if name != b.PAD:
                label = f"{ref['parameters'] / 1e9:.2f}B"
        answers = decode(qs, raw)
        valid, _, hits = score(qs, answers, None)
        rows.append(
            row(
                label,
                valid,
                *(len(hits[u]) for u in scoring.UNITS),
                f"{ref['parameters']:,}",
                f"{ref['bytes']:,}",
                f"{sec:.2f}",
                f"{rss:.1f}",
            )
        )
        if goal:
            shared.append(row(label, *(len(hits[u] & goal[u]) for u in scoring.UNITS)))
    extra = (
        [
            "Shared successes on those same questions against the longer teacher run.",
            "",
            *table("File/Answer/Reversal/Four/Twelve", shared, 1),
        ]
        if shared
        else []
    )
    return [
        "**How do the larger students score with the same inference path?** [Protocol](ACTIVATIONS.md#how-do-the-larger-students-score-with-the-same-inference-path). Raw correct counts for single requests on the fresh panel with a 24-token limit. Pad reproduced the earlier native records before and after running both larger references. Times cover 400 requests including 16 repeats. RSS measures peak host resident memory in MiB. Costs on the references exclude the disabled test connection.",
        "",
        *table(
            "File/Valid/Answer/Reversal/Four/Twelve/Parameters/Bytes/Seconds/RSS",
            rows,
            1,
        ),
        *extra,
    ]


def report():
    if not b.READY.exists():
        return []
    doc = b.checked_files()
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-a-single-model-deliver-its-own-layer-13-signal-at-the-output). "
        + f"One model and a custom inference runner. Four neuron outputs feed one scalar into a learned direction just before final normalization. This connection adds 2,816 parameters and {b.VECTOR.size:,} bytes including four indices. The complete weights total {doc['parameters']:,} parameters and {doc['bytes']:,} bytes. The relative norm error from using one direction for the four signed columns is {doc['relative']:.7f}. The runner is required for this architecture. It receives prompt token IDs alone.",
        "",
        *study(b.DEV),
        *study(b.FRESH, raw=True),
        *study(b.FRESH),
        *tools(),
        *size_controls(),
    ]
