"""Exchange last-block gate and clue activations after the student's own work."""

import math
import subprocess
import sys
import time
from pathlib import Path

import rule_bridge_report as transfer
import rule_compose_trial as trial
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

test, model = trial.test, trial.codes
b = test.b
ROOT = trial.mix.ROOT / "boundary"
CPP = Path("rule_boundary.cpp")
EXE = ROOT / "probe"
BATCH = 24
ARMS = (
    "empty",
    "after",
    "gate",
    "gate-flip",
    "up",
    "up-flip",
    "both",
    "both-flip",
    "nearby",
)
PANELS = {**b.g.t.PANELS, "Fifth": b.fifth}
TRAIN = b.a.TRAIN


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Unknown boundary test")
    return ROOT / (panel + ".json")


def states(panel):
    return marker(panel).with_suffix(".bin")


def job(panel):
    from campaign import Work

    out = marker(panel)
    bench = PANELS[panel]
    deps = [
        trial.marker("project", "logic"),
        bench.INPUTS,
        bench.marker("teacher", 768),
    ]
    if panel == "Fifth":
        deps.append(trial.marker("project", "Fifth"))
    return Work(
        "rule-boundary-" + panel.lower(),
        out,
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "rule_boundary.py",
            panel,
        ),
        tuple(deps),
    )


def sources():
    short, long = test.sources()
    if long.count("int main(") != 1:
        raise ValueError("Unknown long runner")
    return short, long[: long.index("int main(")], CPP.read_text()


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for key, source in zip(
        ("timed_rows.cpp", "timed_deliberation.cpp", CPP.name), sources(), strict=True
    ):
        (ROOT / key).write_text(source)
    test.t.build(ROOT / CPP.name, EXE)


def config(panel):
    marker(panel)
    bench = PANELS[panel]
    sha = model.checked()["files"]["project"]
    spec = read(model.DONE)["config"]
    ids = spec["rows"]
    near = b.g.nearby(ids)
    if set(ids) & set(near) or max(near) >= b.WIDTH:
        raise ValueError("Overlapping control")
    examples = b.g.panel_prompts(bench)
    group = [
        (v[:-3], q.answer, model.NAMES[names[0]])
        for (_, v, names), q in zip(examples, bench.questions(), strict=True)
    ]
    if len(group) != 144 or any(
        len(seq) + 768 > 1024
        or seq[-1] != 34
        or model.NAMES[b.m.r.NAMES.index(answer)] != token
        for seq, answer, token in group
    ):
        raise ValueError("Mismatched answers")
    teacher = transfer.reference(panel, bench, 768)
    if teacher is None or not teacher <= set(range(72)):
        raise ValueError("Missing teacher")
    return {
        "version": 1,
        "panel": panel,
        "model": sha,
        "teacher": sorted(teacher),
        "prompts": digest(group),
        "rows": ids,
        "near": near,
        "arms": list(ARMS),
        "runner": digest(sources()),
        "libs": [
            checksum(test.t.BIN / x)
            for x in ("libllama.so", "libggml.so", "libggml-base.so", "libggml-cuda.so")
        ],
    }, group


def payload(cfg, examples):
    values = [*cfg["rows"], *cfg["near"], len(examples)]
    for seq, _, _ in examples:
        values.extend([len(seq), *seq])
    return (" ".join(map(str, values)) + "\n").encode()


def parse(text, examples, arms=ARMS):
    lines = iter(text.splitlines())
    data = {
        "work": [],
        "results": {arm: {"scores": [], "starts": [], "lengths": []} for arm in arms},
    }
    for i in range(0, len(examples), BATCH):
        for arm in arms:
            limits = [24] * BATCH
            if arm == "after":
                if next(lines) != f"WORK {i}":
                    raise ValueError("Bad batch")
                for _ in range(BATCH):
                    kind, n, total = next(lines).split()
                    data["work"].append([kind, int(n), int(total)])
            if arm not in ("empty", "now"):
                limits = [test.d.allowance(*x) for x in data["work"][-BATCH:]]
            if next(lines) != arm:
                raise ValueError("Wrong intervention")
            row = data["results"][arm]
            for (_, answer, expected), cap in zip(
                examples[i : i + BATCH], limits, strict=True
            ):
                length, first, flag, raw = next(lines).split()
                length, first = int(length), int(first)
                if (
                    flag not in ("0", "1")
                    or not 1 <= length <= cap
                    or not 0 <= first < 131072
                    or (first == 2) != (flag == "1" and length == 1)
                    or (flag == "0" and (length != cap or raw != "-"))
                    or (length == 1 and raw != "-")
                ):
                    raise ValueError("Malformed answer")
                response = (
                    "" if raw == "-" else bytes.fromhex(raw).decode(errors="replace")
                )
                row["scores"].append(test.t.e.classify(response, flag == "1", answer))
                row["starts"].append(int(first == expected))
                row["lengths"].append(length)
        if next(lines) != "RESTORED":
            raise ValueError("No rollback")
    if next(lines, None) is not None:
        raise ValueError("Unexpected trailing data")
    return data


def validate(data, n=144, arms=ARMS):
    if (
        set(data["results"]) != set(arms)
        or len(data["work"]) != n
        or not 0 < data["seconds"] < math.inf
        or set(data["buffers"]) != {"model", "compute", "KV"}
        or not all(0 < v < math.inf for v in data["buffers"].values())
    ):
        raise ValueError("Bad boundary test")
    for k, v in data["results"].items():
        if set(v) != {"scores", "starts", "lengths"} or any(
            len(s) != n for s in v.values()
        ):
            raise ValueError("Incomplete panel")
        for i, (score, first, length) in enumerate(
            zip(v["scores"], v["starts"], v["lengths"], strict=True)
        ):
            cap = 24 if k in ("empty", "now") else test.d.allowance(*data["work"][i])
            if (
                score not in test.t.e.KINDS
                or first not in (0, 1)
                or not 1 <= length <= cap
                or (score == "timeout" and length != cap)
            ):
                raise ValueError("Inconsistent reply")


def checked(panel):
    doc = read(marker(panel))
    cfg, _ = config(panel)
    if (
        cfg != doc["config"]
        or doc["digest"] != digest(doc["data"])
        or states(panel).stat().st_size != 144 * 2 * (3072 + 48) * 4
        or checksum(states(panel)) != doc["data"]["states"]
    ):
        raise ValueError("Changed boundary intervention")
    validate(doc["data"])
    return doc["data"]


def run(panel):
    cfg, group = config(panel)
    path = model.path("project")
    if checksum(path) != cfg["model"]:
        raise ValueError("Wrong starting file")
    build()
    temp = states(panel).with_suffix(".partial")
    log = marker(panel).with_suffix(".log")
    with log.open("wb") as out:
        begin = time.monotonic()
        p = subprocess.run(
            [str(EXE), str(path), str(temp)],
            input=payload(cfg, group),
            stdout=subprocess.PIPE,
            stderr=out,
            check=True,
        )
        elapsed = time.monotonic() - begin
    data = parse(p.stdout.decode("ascii"), group)
    data.update(
        seconds=elapsed,
        states=checksum(temp),
        buffers=test.d.budgets(
            log.read_text(errors="replace"), test.d.t.m.BASE, adapter=False
        ),
    )
    validate(data)
    if (
        temp.stat().st_size != 144 * 2 * (3072 + 48) * 4
        or cfg != config(panel)[0]
        or checksum(path) != cfg["model"]
    ):
        raise ValueError("Boundary study changed")
    temp.replace(states(panel))
    write(marker(panel), {"config": cfg, "data": data, "digest": digest(data)})
    print(
        "Verified",
        panel,
        {
            k: len(test.t.e.pairs(v["scores"]))
            for k, v in checked(panel)["results"].items()
        },
    )


if __name__ == "__main__":
    run(sys.argv[1])
