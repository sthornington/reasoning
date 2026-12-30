"""Compare decisions and every intermediate check under a change of identifiers."""

import dense_alias_trial as trial
import dense_atoms_report as audit
from followups import row
from width_study import read

d = trial.direct
LABELS = ("Letters", "Names", "Fixed")
N = 68


def answers(values, gold):
    if len(values) != len(gold) or any(i not in range(-1, 4) for i in values):
        raise ValueError("Invalid choices")
    hits = [v == y for v, y in zip(values, gold, strict=True)]
    return {"choices": values, "right": sum(hits), "groups": audit.solved(hits, 4)}


def decide(cases, labels, outputs, *, controller):
    if len(cases) != len(labels) or len(cases) != len(outputs) or not cases:
        raise ValueError("Mismatched questions")
    choices = []
    checks = []
    for parts, label, response in zip(cases, labels, outputs, strict=True):
        if label not in range(4):
            raise ValueError("Wrong target")
        names = parts[0]
        if controller:
            checks.append(audit.verify(parts, names[label], response))
            response = response[2]
        choices.append(names.index(response) if response in names else -1)
    result = answers(choices, labels)
    if controller:
        truths, counts, correct, complete = zip(*checks, strict=True)
        if audit.solved(correct, 4) != result["groups"]:
            raise ValueError("Changed controller mapping")
        result.update(
            truth=sum(truths), count=sum(counts), verified=audit.solved(complete, 4)
        )
    return result


def agreement(first, second):
    same = [
        u == v and u >= 0
        for u, v in zip(first["choices"], second["choices"], strict=True)
    ]
    overlap = first["groups"] & second["groups"]
    if not overlap <= audit.solved(same, 4):
        raise ValueError("Inconsistent reference indices")
    return sum(same), len(audit.solved(same, 4)), overlap


def measure(k, runner=trial):
    panel = trial.s.checked()
    cases = trial.inputs()
    gold = [x[0].index(q[2]) for x, q in zip(cases[:N], panel[::2], strict=True)]
    if len(cases) != 3 * N or any(
        x[0][i] != q[2]
        for x, i, q in zip(cases[N : 2 * N], gold, panel[1::2], strict=True)
    ):
        raise ValueError("Different answers after substitution")
    controller = k not in (d.TEACHER, d.STUDENT)
    if controller:
        outputs = runner.checked(k)
        data = read(runner.marker(k))["data"]
        costs = row(
            k,
            3 * N,
            21 * 3 * N,
            sum(len(v["rows"]) for v in data.values()),
            sum(x[0] for v in data.values() for x in v["rows"]),
            "—",
            f"{sum(v['seconds'] for v in data.values()):.2f}",
        )
    else:
        rows = d.checked(k)
        outputs = [z[1] for j in (0, 1) for z in rows[j::2]]
        costs = row(
            k,
            2 * N,
            2 * N,
            2 * N,
            "—",
            sum(z[2] for z in rows),
            f"{sum(z[5] for z in rows):.2f}",
        )
    if len(outputs) != (3 if controller else 2) * N:
        raise ValueError("Incomplete panel")
    result = [
        decide(cases[i : i + N], gold, outputs[i : i + N], controller=controller)
        for i in range(0, len(outputs), N)
    ]
    if not controller:
        for j, v in enumerate(result):
            finished = [x[3] for x in rows[j::2]]
            v.update(
                unfinished=len(finished) - sum(finished),
                completed=audit.solved(finished, 4),
                wrong=sum(finished) - v["right"],
            )
            if not v["groups"] <= v["completed"] or v["wrong"] < 0:
                raise ValueError("Unfinished success")
    return result, costs


def report():
    if not d.marker(d.TEACHER).exists():
        return []
    results = []
    pairs = []
    costs = []
    teacher = None
    completed = None
    for k in (d.TEACHER, d.STUDENT, *trial.ORDER):
        file = d.marker(k) if k in (d.TEACHER, d.STUDENT) else trial.marker(k)
        if not file.exists():
            break
        metrics, cost = measure(k)
        costs.append(cost)
        same, same_groups, both = agreement(*metrics[:2])
        if k == d.TEACHER:
            teacher = [metrics[0]["groups"], metrics[1]["groups"], both]
            completed = [v["completed"] for v in metrics]
            completed.append(completed[0] & completed[1])
        pairs.append(
            row(
                k,
                same,
                same_groups,
                len(both),
                len(teacher[2] - both),
                len(metrics[0]["groups"] - metrics[1]["groups"]),
                len(metrics[1]["groups"] - metrics[0]["groups"]),
            )
        )
        for j, v in enumerate(metrics):
            ok = v["groups"]
            results.append(
                row(
                    k,
                    LABELS[j],
                    v["right"],
                    len(ok),
                    "—" if "verified" not in v else len(v["verified"]),
                    len(ok & teacher[j]),
                    len(teacher[j] - ok),
                    len((ok - teacher[j]) & completed[j]),
                    len(ok - completed[j]),
                    v.get("wrong", "—"),
                    v.get("unfinished", "—"),
                    v.get("truth", "—"),
                    v.get("count", "—"),
                )
            )
    return [
        "### What changes when letters become names?",
        "",
        "The [frozen comparison](ACTIVATIONS.md#do-names-change-reasoning-when-the-puzzle-is-held-fixed) uses 17 previously unseen structures, each with four questions in two vocabularies. All four answers must be right for a group win. Teacher and student answer directly with 768 tokens. The teacher stops its own deliberation. The student reserves room for its answer. We use exact answers after dropping outside whitespace.",
        "",
        "All further rows use 21 restricted decisions per puzzle. Plain uses the unedited student. Outcome adds the truth edit learned from the teacher’s winning options. Swap adds the layer-22 count edit to outcome. Bonus adds the count bias to outcome. Count applies only that bias to plain. Thresholds uses the YES and count biases on plain. Reopen checks a fresh unedited replay.",
        "",
        "Fixed assigns four letters by option position. The two versions become identical and are evaluated once. Compare fixed with groups the teacher solved in both original versions. Only those groups qualify for the fixed Kept and Missed columns. Added splits extra groups by whether the teacher finished every reply in the group. The fixed row requires the teacher to finish both forms. Wrong counts finished direct answers that missed the key, including invalid formats. Unfinished counts direct replies without a stopping signal. Verified requires every intermediate judgment, count and choice. Counts are scored against the model's own decisions.",
        "",
        "| File | Form | Right /68 | Groups /17 | Verified | Kept | Missed | Added finished | Added unfinished | Wrong | Unfinished | Truth /1088 | Counts /272 |",
        "|---|---|" + "---:|" * 11,
        *results,
        "",
        "Agreement requires a legal answer in both versions, in the same option position, even if wrong. Both requires all eight answers in the group to be correct. The two rightmost columns count groups solved in just one form. The fixed controller is excluded from agreement.",
        "",
        "| File | Agree /68 | Groups agree /17 | Both /17 | Teacher both missed | Letters only | Names only |",
        "|---|" + "---:|" * 6,
        *pairs,
        "",
        "Direct times include batched generation and exclude model startup. Controller times include three launches, model loading and internal replay checks. The controller reuses identical prompts across all three forms. Unique queries and input tokens exclude replay checks. These different workloads do not estimate standalone latency.",
        "",
        "| File | Questions | Decisions | Queries | Input tokens | Direct output tokens | Seconds |",
        "|---|" + "---:|" * 6,
        *costs,
        "",
    ]


def narrow():
    import dense_narrow_trial as n

    if not n.marker(n.BASE).is_file():
        return []
    wide = trial.a.d.packed()["bytes"]
    info = n.fit.records()
    size = info["files"][n.OUTCOME]["bytes"]
    physical = n.n.config()
    bounds = n.fit.checked()
    reference, _ = measure(d.TEACHER)
    teachers = [x["groups"] for x in reference]
    teachers.append(teachers[0] & teachers[1])
    lines = [
        "### Does the truth edit transfer to fewer physical parameters?",
        "",
        f"The [smaller model test](ACTIVATIONS.md#will-the-same-truth-objective-transfer-to-a-smaller-physical-model) changes the base from 3,244,981,248 parameters in {wide:,} bytes to {physical['parameters']:,} parameters in {physical['bytes']:,} bytes. The truth adapter adds 6,144 parameters in {size:,} bytes. It uses the same training questions and algorithm on the narrower hidden states. For the 512 earlier histories the narrower run uses direct measurements and the wider run uses reconstructed features.",
        "",
        f"The compact YES adjustment is {info['offset']:+.3f}. The count adjustment is {bounds['bias']:+.3f}. Its feasible interval has signed width {bounds['interval']:+.3f}. A negative width means no single shift toward two can solve all original orders. Shuffle uses permuted teacher winners. Changes are relative to the corresponding wide condition. Fixed compares against teacher wins common to both versions. Seconds cover all three forms in a single run.",
        "",
        "| File | Form | Right /68 | Groups /17 | Verified | Kept | Missed | Won versus wide | Lost versus wide | Seconds |",
        "|---|---|" + "---:|" * 8,
    ]
    for k in n.ORDER:
        if not n.marker(k).exists():
            break
        metrics, _ = measure(k, n)
        earlier = measure(k)[0] if k in trial.ORDER else None
        elapsed = sum(x["seconds"] for x in read(n.marker(k))["data"].values())
        for j, v in enumerate(metrics):
            old = earlier[j]["groups"] if earlier else None
            current = v["groups"]
            lines.append(
                row(
                    k,
                    LABELS[j],
                    v["right"],
                    len(current),
                    len(v["verified"]),
                    len(current & teachers[j]),
                    len(teachers[j] - current),
                    len(current - old) if old is not None else "—",
                    len(old - current) if old is not None else "—",
                    f"{elapsed:.2f}",
                )
            )
    return [*lines, ""]
