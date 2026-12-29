"""Compare causal depth choices at opening versus later verified training positions."""

import math
import sys
from statistics import mean
from time import monotonic

import rule_joint_fit as fit
import rule_joint_replay as replay
import rule_span_inputs as inputs
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

j = fit.j
ROOT = inputs.ROOT
SCAN = ROOT / "scan.json"
METHODS = ("open", "span")
DEPTHS = (2, 4, 8)
ARMS = {m + str(n): n for n in DEPTHS for m in METHODS}
WIDER = (False, True, False, True, False, False, False, False)
BLOCKS = tuple(i for i in j.BLOCKS if i != 14)
STAGES = ("opening", "middle", "decision")
CAP = 116


def scan_job():
    from campaign import Work

    return Work(
        "rule-span-scan", SCAN, (*j.job().command[:-1], "rule_span.py"), (inputs.DONE,)
    )


def sources(native=False):
    head, body, cpp = replay.sources() if native else j.sources()
    if cpp.count("n<=44") != 1:
        raise ValueError("Unknown trial size")
    return (
        head,
        body,
        cpp.replace("n<=44", f"n<={CAP}").replace("1 to 44", f"1 to {CAP}"),
    )


def build(native=False):
    src = ROOT / ("native" if native else "probe")
    src.mkdir(parents=True, exist_ok=True)
    for name, code in zip(
        ("network_head.h", "network_body.h", "sample.cpp"), sources(native), strict=True
    ):
        (src / name).write_text(code)
    j.g.t.r.test.t.build(src / "sample.cpp", src / "sample")
    return src / "sample"


def groups(data):
    return [
        [(kind, split, seqs[i], [], 1) for kind, seqs in rows if i < len(seqs)]
        for split, rows in zip(j.PARTS, data, strict=True)
        for i in range(3)
    ]


def config():
    cfg, _, model = j.config()
    panels = groups(inputs.checked())
    if list(map(len, panels)) != [22, 18, 18] * 2 or sum(map(len, panels)) != CAP:
        raise ValueError("Missing stage")
    return (
        {
            "version": 1,
            "source": cfg["source"],
            "prompts": digest(panels),
            "control": digest(cfg),
            "program": digest(sources()),
            "eligible": list(BLOCKS),
            "wider": list(WIDER),
            "depths": list(DEPTHS),
        },
        panels,
        model,
    )


def per_task(panel, readings):
    values = {}
    for (skill, *_), (token, kl) in zip(panel, readings, strict=True):
        if (
            skill not in inputs.KINDS
            or type(token) is not int
            or not 0 <= token < 131072
            or not 0 <= kl < math.inf
        ):
            raise ValueError("Invalid observation")
        values.setdefault(skill, []).append(-math.expm1(-kl))
    return {k: mean(v) for k, v in values.items()}


def score(stages):
    if len(stages) not in (1, 3) or any(
        set(stage) != set(inputs.KINDS[int(i > 0) :]) for i, stage in enumerate(stages)
    ):
        raise ValueError("Missing task")
    return mean(mean(stage[k] for stage in stages if k in stage) for k in inputs.KINDS)


def experiment(panels, source, evaluate):
    if (
        len(panels) != 6
        or len(source) != 6
        or any(
            len(g) != len(s)
            or any(type(v) is not int or not 0 <= v < 131072 for v in s)
            for g, s in zip(panels, source, strict=True)
        )
    ):
        raise ValueError("Changed reference")
    records = [{} for _ in panels]

    def measure(idx, layout):
        key = str(j.mask(layout))
        if key not in records[idx]:
            records[idx][key] = evaluate(idx, sorted(layout))
        return per_task(panels[idx], records[idx][key])

    history = {}
    for name in METHODS:
        picked = []
        path = []
        for wide in WIDER:
            candidates = [
                i for i in BLOCKS if i not in picked and (i in j.f.WIDE) == wide
            ]
            values = {
                i: score(
                    [
                        measure(idx, picked + [i])
                        for idx in range(1 if name == "open" else 3)
                    ]
                )
                for i in candidates
            }
            best = min(values, key=lambda i: (values[i], i))
            picked.append(best)
            path.append(
                {"block": best, "cost": values[best], "candidates": len(candidates)}
            )
        history[name] = path

    for layout in layouts(history).values():
        for idx in range(len(panels)):
            measure(idx, layout)
    return {"source": source, "history": history, "records": records}


def layouts(history):
    return {k: sorted(v["block"] for v in history[k[:-1]][:n]) for k, n in ARMS.items()}


def verify(panels, data):
    def saved(idx, layout):
        return data["records"][idx][str(j.mask(layout))]

    if experiment(panels, data["source"], saved) != data:
        raise ValueError("Changed choices")


def checked():
    doc = read(SCAN)
    cfg, panels, _ = config()
    data = doc["data"]
    if doc["config"] != cfg or digest(data) != doc["digest"]:
        raise ValueError("Different depth scan")
    verify(panels, data)
    return data


def run():
    cfg, panels, model = config()
    if checksum(model) != cfg["source"]:
        raise ValueError("Changed student")
    exe = build()

    def scan(evaluate, source):
        return experiment(panels, source, evaluate)

    start = monotonic()
    data = j.interact(model, panels, scan, logs=ROOT, executable=exe)
    verify(panels, data)
    if cfg != config()[0] or checksum(model) != cfg["source"]:
        raise ValueError("Source changed during scan")
    write(SCAN, {"config": cfg, "data": data, "digest": digest(data)})
    print(
        "Verified causal depth scan",
        layouts(data["history"]),
        round(monotonic() - start, 2),
    )


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise ValueError("No arguments expected")
    run()
