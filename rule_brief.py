"""Change just the advice before deliberation, holding the full budget fixed."""

import rule_deliberation as d
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

t = d.t
PANELS = ("Confirmation", "Fourth")
ROOT = d.ROOT / "brief"


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Unexpected prompt panel")
    return ROOT / (panel + ".json")


def job(panel):
    from campaign import Work

    return Work(
        "rule-brief-" + panel.lower(),
        marker(panel),
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "rule_brief.py",
            panel,
        ),
        (d.marker(panel), t.DONE, t.PANELS[panel].INPUTS),
    )


def opened(short, extended):
    if (
        short[:2] != [1, 17]
        or short[-4:] != [34, *d.reserve.END]
        or short.count(18) != 1
        or extended.count(18) != 1
        or short.index(18) != 16
        or extended.index(18) != 137
        or short[:15] != extended[:15]
        or short[16:-3] != extended[137:]
        or len(extended) + d.LIMIT > 1024
    ):
        raise ValueError("Changed question, boundary, or conditions")
    return short[:-3]


def config(panel):
    cfg, examples = d.config(panel)
    if read(d.marker(panel))["config"] != cfg:
        raise ValueError("Changed reference long experiment")
    b = t.PANELS[panel]
    ids = b.verified(read(b.INPUTS))[24]
    seqs = [
        (opened(ids[t.m.r.live.DIRECT, q.prompt], p), gold)
        for q, (p, gold) in zip(b.questions(), examples, strict=True)
    ]
    return {
        **cfg,
        "reference": digest(cfg),
        "prompts": digest(seqs),
        "guidance": "brief",
    }, seqs


def checked(panel):
    doc = read(marker(panel))
    if config(panel)[0] != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed short instruction")
    d.validate(doc["data"])
    return doc["data"]


def run(panel):
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, examples = config(panel)
    data = d.execute(cfg, examples, ROOT / (panel + ".log"))
    if cfg != config(panel)[0]:
        raise ValueError("Changed brief inputs")
    write(marker(panel), {"config": cfg, "data": data, "digest": digest(data)})
    checked(panel)
    print(panel, [(k, len(t.e.pairs(v["scores"]))) for k, v in data["modes"].items()])


def report():
    from signed_transfer import answers
    from timed_report import change

    rows, costs = [], []
    for panel in PANELS:
        if not marker(panel).exists():
            continue
        b = t.PANELS[panel]
        teacher = answers(b.questions(), b.checked("teacher", 768)[0]["rows"])
        long = d.checked(panel)
        brief = checked(panel)
        for mode, label in t.MODES.items():
            a, b2 = [t.e.pairs(data["modes"][mode]["scores"]) for data in (long, brief)]
            rows.append(
                row(
                    panel,
                    label,
                    len(a),
                    len(b2),
                    *change(a, b2),
                    len(b2 & teacher),
                    len(teacher - b2),
                    len(teacher & (b2 - a)),
                    len(teacher & (a - b2)),
                )
            )
        for name, data in (("Extended", long), ("Brief", brief)):
            flags = [v[0] for v in data["work"]]
            arm = data["modes"]["10"]
            costs.append(
                row(
                    panel,
                    name,
                    *[flags.count(k) for k in d.STATES],
                    arm["scores"].count("correct"),
                    arm["scores"].count("timeout"),
                    sum(v[2] for v in data["work"]) + sum(arm["lengths"]),
                    f"{data['seconds'] + arm['seconds']:.1f}",
                    f"{sum(data['buffers'].values()):,.2f}",
                )
            )
    if not rows:
        return []
    return [
        "### Does a shorter instruction preserve more reasoning at 768 tokens?",
        "",
        "The [brief instruction test](ACTIVATIONS.md#does-the-short-instruction-also-help-when-the-student-can-think) removes the extended system guidance but keeps the 768-token work and answer policy. The student generates its own work under each instruction. Each timing uses the same cached work within that instruction. Gains and losses compare brief to extended. Each panel has 72 pairs. The final four columns cover pairs that the 120B teacher solved.",
        "",
        "| Panel | Answer timing | Extended | Brief | Gained | Lost | Net 95% interval | Teacher kept | Missed | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
        *rows,
        "",
        "These are individual replies with first-token amplification. Natural, early and limit describe how the work phase ends. Timeout counts incomplete answers. Seconds include work and the answer phase.",
        "",
        "| Panel | Instruction | Natural | Early | Limit | Right /144 | Timeout | Tokens | Seconds | CUDA MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
