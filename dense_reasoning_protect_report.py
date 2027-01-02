"""Aggregate the protected-input correction and its measured side effects."""

import dense_reasoning_lattice_report as base
import dense_reasoning_protect_replay as replay
from dense_channel_report import table
from followups import row

k, t = replay.k, replay.t
ANCHOR = "can-we-repair-a-choice-while-protecting-earlier-decisions"


def milestones():
    for job in (*t.jobs(), *k.jobs(), *replay.jobs()):
        yield job.marker


def report(assessment):
    if not t.DONE.exists():
        return []
    t.checked()
    parent = replay.decode(t.DATA)
    labels = [v for _, v in t.requests()]
    actual = []
    for arm in (k.PARENT, *k.ARMS):
        if arm == k.PARENT:
            current = parent
        elif replay.marker(arm).exists():
            current = replay.checked(arm)
        else:
            continue
        for group, stats in replay.summarize(parent, current, labels).items():
            actual.append(row(arm, group, *stats[:6], *(f"{x:.5f}" for x in stats[6:])))
    result = [
        f"**Can we repair a choice while protecting earlier decisions?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "These are next-token decisions on training histories supplied to the runtime. The first row group uses the file before repair. Each subsequent file must reproduce the input to the edited projection byte for byte. Lost and gained count correct top choices relative to that first file. Changed also counts transitions between wrong answers. Drift measures the shift in the two exit logits. The B-first exits are repair targets. The other 768 steps are controls.",
        "",
        *table(
            "File/Step/Count/Before/After/Lost/Gained/Changed/RMS drift/Peak drift",
            actual,
            2,
        ),
    ]
    if not k.DONE.exists():
        return result
    doc = k.checked()
    shifts, fit = [], []
    for name in k.ARMS:
        item = doc["edits"][name]
        shifts.append(
            row(
                name,
                item["moved"],
                f"{item['norm']:.4f}",
                f"{item['error']:.5f}",
                *(f"{v:.5g}" for v in item["projection"]),
            )
        )
        for stage in ("before", "after"):
            fit.append(row(name, stage, *item[stage]))
    return [
        *result,
        "The correction targets two exit scores and uses 1,392 protected inputs. The following estimates hold normalization and the strongest competing token outside the two exits fixed. Drift is over all protected inputs. Relative error compares the two intended score directions with those recovered from the integer weights. Changed weights count differences from the previous decision edit.",
        "",
        *table(
            "File/Changed weights/Edit norm/Relative error/Float RMS/Float peak/Encoded RMS/Encoded peak",
            shifts,
            1,
        ),
        "Before and after refer to encoding the edit. Valid and correct count 384 individual training exits. Each layout counts 24 rooms, requiring both signals in two wordings. These estimates exclude scanner and stopping behavior.",
        "",
        *table(
            "File/Encoding/Valid/Correct/Plain/Relabel/Reverse/Both",
            [row(k.PARENT, "measured", *doc["reference"]), *fit],
            2,
        ),
        "Free play appears in the [development games](#does-the-student-follow-the-rule-if-the-exits-trade-places) and [unfamiliar games](#does-the-exit-edit-transfer-to-unfamiliar-signals). The broad comparisons below require independent generation.",
        "",
        *base.comparisons(
            assessment, True, decisions=k, parent=(k.PARENT, k.m.runtime())
        ),
    ]
