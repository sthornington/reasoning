"""Test the value of shared coordinates after a further deployment cut."""

import dense_scale_inherit_anatomy as anatomy
import dense_scale_inherit_trial as trial
import dense_scale_verdict_report as prior
from dense_channel_report import table
from followups import row

t = trial.fit
w, z = trial.w, prior.earlier
TITLE = "**Can a correction survive a further physical cut?**"
FREE = "**What does the 2.28B student keep on its own?**"


def milestones():
    yield t.READY
    yield t.HELD
    yield anatomy.READY
    yield trial.writer.marker(w.WRITE, t.RESET)


def transfer_passed(data):
    return all(
        data[name][t.MATCH] < min(data[name][m] for m in (t.BLANK, t.SHIFT, t.SLICE))
        for name in w.PANELS
    )


def maintained(scores):
    a = z.counts(scores[t.MATCH])
    for m in (t.BASE, t.NONE, t.SLICE, t.BLANK, t.SHIFT):
        b = z.counts(scores[m])
        if a[3] <= b[3] or any(u < v for u, v in zip(a[:3], b[:3], strict=True)):
            return False
    return True


def initialization():
    doc = t.checked(verify=True)
    src = t.f.deployment(t.f.GUIDE)[1]
    base = t.deployment(t.BASE)[1]
    ref = doc["refs"][t.MATCH]
    reduction = 1 - ref["bytes"] / src["bytes"]
    rows = [
        row(k, item["parameters"], item["bytes"])
        for k, item in (("Guide", src), ("Original", base), ("Each candidate", ref))
    ]
    error = [row(m, f"{doc['error'][m]:.6f}", f"{doc['locks'][m]:.6g}") for m in t.ARMS]
    lines = [
        TITLE
        + f" [Protocol](ACTIVATIONS.md#does-a-learned-correction-survive-another-physical-cut). The new files use {src['parameters'] - ref['parameters']:,} fewer parameters than Guide and {reduction:.2%} fewer bytes. The four output directions are unchanged. The smaller file retains 13 of Guide's 21 channel groups at layer 22.",
        "",
        *table("File/Parameters/Bytes", rows, 1),
        f"Pad adds unused capacity. Slice keeps the surviving rows. Reducing the stored rank from 16 to 8 changes {doc['rounding'][0]:,} input coefficients through half-precision rounding. The largest absolute difference is {doc['rounding'][1]:.3g}. Match fits the remaining difference after projecting Slice away from {doc['solve'][0]:,} directions in the smaller file. Blank and Shift use the same procedure starting at zero or with a six-group rotation. Training error compares the squared difference from Guide to the size of its update just before the 188 proposals. Protected measures unwanted squared activity on the locked positions with the same denominator.",
        "",
        *table("Candidate/Training error/Protected", error, 1),
    ]
    if t.HELD.is_file():
        data = t.tested()
        rows = [
            row(m, *(f"{data[k][m]:.6f}" for k in (*w.PANELS, "all"))) for m in t.ARMS
        ]
        lines.extend(
            [
                f"Match {'passed' if transfer_passed(data) else 'failed'} the test of shared coordinates on unseen proposal activations. Lower relative squared error is better. The prompts here come from the same two diagnostic panels as the independent answer test.",
                "",
                *table("File/First/Second/Pooled", rows, 1),
            ]
        )
    if anatomy.READY.is_file():
        measurements = anatomy.checked()
        contrast = []
        for name in anatomy.PANELS:
            for m in anatomy.METHODS:
                *metrics, n = measurements[name][m]
                contrast.append(
                    row(name, anatomy.baseline(m), m, *(f"{x:.5f}" for x in metrics), n)
                )
        lines.extend(
            [
                "Exploratory analysis of the stored files. For Slice, compare with Pad. For Match and Shift, compare with Blank. The residual is the Guide update still missing from the comparison file. The change is the extra update introduced by the candidate. Size is the squared length of the change. Alignment is twice its inner product with the residual. Both divide by the squared length of Guide’s update. Size minus Alignment equals the increase in relative error. Cosine measures direction alone.",
                "",
                "Negative error changes favor the candidate. Low and High are the central 95% range across 20,000 paired resamples of whole problems within each panel and family. Wins counts problems with lower error, out of 16 per panel or 32 pooled. These ranges only describe this one pair of student widths.",
                "",
                *table(
                    "Panel/From/To/Size/Alignment/Cosine/Error change/Low/High/Wins",
                    contrast,
                    3,
                ),
            ]
        )
    return lines


def free():
    trial.checked(w.WRITE, t.RESET)
    guide = t.f.GUIDE
    docs = {
        guide: prior.trial.free_check(w.WRITE, guide),
        **{m: trial.checked(w.WRITE, m) for m in trial.ORDER[:-1]},
    }
    costs = []
    for m, doc in docs.items():
        ref = (t.f if m == guide else t).deployment(m)[1]
        costs.append(
            row(
                m,
                ref["parameters"],
                ref["bytes"],
                f"{sum(doc['buffers'].values()):.2f}",
                f"{doc['seconds']:.2f}",
            )
        )
    rows, diffs = [], []
    passed = True
    for name in w.PANELS:
        qs, part, target, groups = z.sample(name)
        teacher = z.split(target)
        rows.append(row(name, "120B", *z.counts(teacher), 0, 0, "–", "–"))
        scores = {}
        for m, doc in docs.items():
            answers = doc["rows"][part]
            scores[m] = z.hits(qs, answers, target)
            rows.append(
                row(
                    name,
                    m,
                    *z.counts(scores[m]),
                    *(len(teacher[i] - scores[m][i]) for i in (0, 3)),
                    *z.rate(answers),
                )
            )
        passed &= maintained(scores)
        for ref in docs:
            if ref != t.MATCH:
                diffs.extend(
                    prior.differences(
                        name, t.MATCH, ref, t.MATCH, scores, teacher, groups
                    )
                )
    return [
        FREE
        + f" Match {'passed' if passed else 'failed'} the smaller-file comparison. These are the teacher successes retained after generating independent work. Missed and Lost four count the gap to the teacher. The original 2.28B file produced identical answers and work after restoration.",
        "",
        *table(
            "Panel/File/Answers/Less/At least/Four/Twelve/Missed/Lost four/Tokens/Limits",
            rows,
            2,
        ),
        *prior.diagnosis(diffs),
        "File size, reported runtime buffers and generation time for both panels.",
        "",
        *table("File/Parameters/Bytes/MiB/Seconds", costs, 1),
    ]


def report():
    if not t.READY.is_file():
        return []
    lines = initialization()
    if trial.writer.marker(w.WRITE, t.RESET).is_file():
        lines += free()
    return lines
