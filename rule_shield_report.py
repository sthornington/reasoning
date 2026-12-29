"""Aggregate the protected code-step study and repeat on a new teacher panel."""

import rule_family_stats as families
import rule_recovery as recovery
import rule_shield as fit
import rule_sixth as sixth
import rule_time_gate_report as basis
from followups import row
from width_study import read

r = fit.r


def split(direct, work, initial, current, mask):
    """Split long-budget gains by success on the original immediate response."""
    if not (direct | work | initial | current | mask) <= set(range(72)):
        raise ValueError("Wrong pair identifiers")
    gain = (current - work) & mask
    loss = (work - current) & mask
    return [
        len(initial & mask),
        len((initial - direct) & mask),
        len((direct - initial) & mask),
        len(current & mask),
        len(gain & direct),
        len(gain - direct),
        len(loss & direct),
        len(loss - direct),
    ]


def recovery_table(panel, teacher, static, direct):
    if "project" not in direct or "project" not in static:
        return []
    rows = []
    masks = {"All": set(range(72))}
    if teacher is not None:
        masks["Teacher"] = teacher
    for prompt in ("extended", "brief"):
        baseline = direct["project"][prompt]
        for k, responses in direct.items():
            if k not in static:
                continue
            for subset, mask in masks.items():
                counts = split(
                    baseline, static["project"], responses[prompt], static[k], mask
                )
                rows.append(row(prompt, k, subset, len(mask), *counts))
    return [
        f"### Which {panel} gains were already within reach?",
        "",
        "The [recovery test](ACTIVATIONS.md#did-the-edit-recover-answers-the-student-already-gave) compares each standalone file with Project on the same pairs. Immediate uses 24 tokens. Work uses 768 tokens and the extended instruction throughout. Each prompt section uses the same Work results. Only the extended instruction keeps the prefix identical up to the start of work. Teacher rows restrict both budgets to the pairs the 120B teacher solved with 768 tokens.",
        "",
        "Immediate gains and losses compare immediate replies. The last four columns split gains and losses after work according to whether Project solved the pair immediately. A recovered pair was correct immediately in Project, wrong in Project after work and correct after work in the edited file. Other gains were wrong on both Project attempts with that prompt comparison. They do not establish a new reasoning skill.",
        "",
        "| Prompt | File | Subset | Pairs | Immediate | Gained | Lost | Work | Recovered | Other gains | Lost from immediate successes | Other losses |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def repeat(study):
    teacher = None
    scores = {}
    immediate = {}
    rows = []
    if sixth.marker("teacher").exists():
        teacher = r.transfer.reference("Sixth", sixth, 768)
        if teacher is None:
            raise ValueError("Missing teacher scores")
    for k in (*sixth.STATIC, *sixth.SWAP):
        if not sixth.marker(k).exists():
            continue
        doc = sixth.checked(k, study_data=study)
        arm = doc["modes"]["10" if k in sixth.SWAP else "00"]
        hits = basis.PAIRS(arm["scores"])
        scores[k] = hits
        if k in sixth.STATIC and recovery.marker(k).exists():
            direct = recovery.checked(k, study)["modes"]["00"]["scores"]
            immediate[k] = {p: basis.PAIRS(flags) for p, flags in direct.items()}
        if k == "project":
            base = hits
            original = basis.correct(arm["scores"])
        good = basis.correct(arm["scores"])
        results = basis.comparison(base, hits, teacher)
        rows.append(
            row(
                k,
                len(good),
                len(good - original),
                len(original - good),
                *results[1:],
                sum(a[0] == "limit" for a in doc["work"]),
                f"{doc['seconds'] + arm['seconds']:.2f}",
                f"{sum(doc['buffers'].values()):,.2f}",
            )
        )
    if not rows:
        return []
    return [
        "### Does the effect repeat on twelve new groups?",
        "",
        "The [sixth panel](ACTIVATIONS.md#does-the-timing-effect-repeat-across-new-logic-problems) uses twelve new sets of people and the same puzzle generator. Each group contains six pairs. Both answers must be correct. All changes compare with Project at 768 tokens. Rows starting with first use the specified gate rows for one answer token after working with Project. They are timing interventions. The other files run independently. Teacher overlaps appear once the 120B run is verified. Time excludes loading. Buffers are runtime allocations.",
        "",
        "| Method | Answers /144 | Added | Lost | Pairs /72 | Pairs gained | Pairs lost | Teacher | Kept | Missed | Teacher gains | Teacher losses | At cap | Seconds | GPU MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *(
            families.table(sixth, teacher, scores)
            if teacher is not None and len(scores) > 1
            else []
        ),
        *recovery_table("Sixth", teacher, scores, immediate),
    ]


@r.trial.mix.source_snapshot()
def report():
    if not fit.DONE.exists():
        return []
    study = fit.checked()
    cfg = read(fit.DONE)["config"]
    old = read(fit.f.DONE)["data"]["changes"]["matched"]
    changes = {"project": (0, 0), "matched": old, **study["changes"]}
    rows = []
    for k, (n, norm) in changes.items():
        rows.append(
            row(k, f"{n:,}", f"{norm:.4f}", *(f"{v:.4f}" for v in study["scores"][k]))
        )
    immediate = {}
    results, static = basis.comparisons(
        fit.METHODS,
        study,
        "Which successes did the protected files retain?",
        immediate=immediate,
    )
    return [
        "### Does protecting work and tool calls reduce interference?",
        "",
        f"The [discrete fit](ACTIVATIONS.md#can-discrete-fitting-protect-work-and-complete-tool-requests) uses {cfg['parameters']:,} parameters and {cfg['bytes']:,} bytes per file. Project is the starting file. Matched is the earlier edit. Protected fits 24 individual gate responses while penalizing changes on the other positions. Unprotected fits only the first two groups. Opposite reverses every Protected code change. All code changes preserve scales and offsets and pass exact reversal.",
        "",
        "Measurements are root mean squared differences across individual channels on frozen training states. Answer compares with earlier responses to the same questions. Other columns measure drift relative to Project. Norm is the Euclidean length of the decoded weight change. Work covers eight original positions per training question. Opening and Later refer to 72 verified teacher actions, including the request arguments and stop decisions. Training fit alone cannot establish accurate generation.",
        "",
        "| File | Steps | Norm | Answer /256 | Before /256 | Work /2304 | Opening /72 | Later /538 | Other /64 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *results,
        *(
            families.table(r.b.fifth, basis.targets("Fifth")["Fifth pairs"], static)
            if static
            else []
        ),
        *(
            recovery_table(
                "Fifth", basis.targets("Fifth")["Fifth pairs"], static, immediate
            )
            if immediate
            else []
        ),
        *repeat(study),
    ]
