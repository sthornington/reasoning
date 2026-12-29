"""Compare one frozen projection procedure across distinct dense students."""

import rule_cross as c
import rule_spectrum
from followups import row

n, r = c.n, c.r
LABELS = {c.BASE: "Recipient", **{k: r.ALL[k] for k in c.RANKS}}
TASKS = {
    "minimal": "Search /120",
    "mismatch": "Wrong month /24",
    "reading": "Reading /24",
    "pairs": "Search pairs /60",
    "puzzles": "Puzzles /96",
    "logic": "Logic pairs /24",
    "riddle": "Letter pairs /24",
}


def from_file(k, mode="direct"):
    if mode == "deliberating" and k != "teacher":
        raise ValueError("Only teacher has a longer reference in this comparison")
    if mode not in c.g.t.MODE:
        raise ValueError("Missing reply budget")
    probe = c.direct if mode == "direct" else r
    return {
        **c.g.checked(k, mode)[0],
        "puzzles": {uid for uid, ok in probe.checked(k)[1].items() if ok},
    }


def counts(base, parent, trial, reference):
    covered = base - parent
    return [
        len(trial),
        len(base & trial),
        len(base - trial),
        len(trial - base),
        len(covered),
        len(covered & trial),
        len((base & parent) - trial),
        len(reference),
        len(reference & trial),
        len(reference - trial),
        len(reference & (trial - base)),
        len(reference & (base - trial)),
    ]


def energy(values, k):
    ctrl = n.CONTROLS[k]
    if [v["site"] for v in values] != c.SITES:
        raise ValueError("Changed comparison layers")
    tool = [v[tag][k][0] for v in values for tag in ("web", "argument")]
    reflection = [v[tag][ctrl][0] for v in values for tag in ("web", "argument")]
    rules = [v["rules"][k][0] for v in values]
    return [
        sum(x < y for x, y in zip(tool, reflection, strict=True)),
        *(f"{x:.3%}" for x in (max(tool), min(reflection), min(rules), max(rules))),
    ]


def control(base, parent, trial, mirror):
    at_risk = base - parent
    a, b = at_risk & trial, at_risk & mirror
    return [
        len(at_risk),
        len(a & b),
        len(a - b),
        len(b - a),
        len(at_risk - (a | b)),
        len(trial - mirror),
        len(mirror - trial),
    ]


def compare():
    independent = c.g
    if not n.DONE.exists() or not all(
        independent.marker(key, "direct").exists() and c.direct.marker(key).exists()
        for key in (r.BASE, *c.RANKS)
    ):
        return []
    panel = [
        (
            "2.69B",
            n.checked(),
            {k: from_file(r.BASE if k == c.BASE else k) for k in c.ARMS},
        )
    ]
    for s in (c.EIGHT, c.FOURTEEN):
        if s.done.exists():
            panel.append((s.name, *c.checked(s)))
    refs = {
        mode: c.paired_tasks(from_file("teacher", mode))
        for mode in c.g.t.MODE
        if independent.marker("teacher", mode).exists()
        and (c.direct if mode == "direct" else r).marker("teacher").exists()
    }
    activation, contrast, deployment = [], [], []
    for name, data, raw in panel:
        scores = {k: c.paired_tasks(v) for k, v in raw.items()}
        for k, mirror in n.CONTROLS.items():
            activation.append(row(name, c.RANKS[k], *energy(data["layers"], k)))
            for key in ("minimal", "mismatch", "reading", "puzzles"):
                groups = [scores[t][key] for t in (c.BASE, n.PARENT, k, mirror)]
                contrast.append(row(name, c.RANKS[k], TASKS[key], *control(*groups)))
        for mode, ref in refs.items():
            for k in c.ARMS:
                for key, label in TASKS.items():
                    groups = [scores[t][key] for t in (c.BASE, n.PARENT, k)]
                    deployment.append(
                        row(
                            c.g.t.MODE[mode],
                            name,
                            LABELS[k],
                            label,
                            *counts(*groups, ref[key]),
                        )
                    )
    return [
        "### What did protecting the same inputs preserve across students?",
        "",
        "The same algorithm refits four calculation layers and protects 504 tool positions using each student's own activations. These students share a model family. The 2.69B recipient is narrowed and quantized. The larger checkpoints use native BF16. This comparison tests reproducibility of the procedure across these deployments. It cannot isolate parameter count.",
        "",
        "For each layer check the start of a web call and a later argument position on the independent catalog. Lower counts the comparisons where the protected adapter’s squared response was smaller than that of its matched reflection. All percentages compare response energy to the corresponding calculation parent. Rule columns span four layers on direct puzzle inputs.",
        "",
        "| Student | Rank | Lower /8 | Largest tool | Smallest reflection on tools | Lowest rule | Highest rule |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *activation,
        "",
        "Compare the exact decisions that each recipient made successfully before calculation training and then lost. The next four columns partition these losses by which file recovered them. The last two columns compare the two files across all decisions, including new successes. Wrong month is a subset of Search. The same questions occur at both ranks.",
        "",
        "| Student | Rank | Task | At risk | Both | Projection only | Reflection only | Neither | All projection only | All reflection only |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *contrast,
        "",
        "Every student uses 24 tokens per response. Compare the same 120 independent searches, 24 supplied readings and 96 puzzles to the 120B teacher at each available limit. The longer reference includes deliberation and measures the remaining gap across different budgets. Kept, lost and added compare to the recipient. At risk counts recipient successes lost to calculation training. Recovered counts those a file solves and New losses counts previously successful cases the calculation parent had retained. The final two columns count gains and losses of specific teacher successes relative to the recipient.",
        "",
        "| Teacher tokens | Student | File | Task | Solved | Kept | Lost | Added | At risk | Recovered | New losses | Teacher | Kept | Missed | Gain | Loss |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *deployment,
        "",
        *rule_spectrum.report(panel, refs),
    ]
