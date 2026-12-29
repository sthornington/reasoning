"""Intervene at a natural or forced response boundary after shared student work."""

import math
import subprocess
from pathlib import Path

import answer_reserve as reserve
import rule_timed as t
from binding_portable import checksum
from compact_lora_trial import budgets
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = t.ROOT / "long"
CPP = Path("timed_deliberation.cpp")
EXE = ROOT / "runner"
BATCH = 24
LIMIT = 768
STATES = ("closed", "early", "limit")


def marker(panel):
    if panel not in t.PANELS:
        raise ValueError("Unknown panel")
    return ROOT / (panel + ".json")


def job(panel):
    from campaign import Work

    bench = t.PANELS[panel]
    return Work(
        "rule-deliberation-" + panel.lower(),
        marker(panel),
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "rule_deliberation.py",
            panel,
        ),
        (t.DONE, bench.INPUTS, bench.marker("teacher", LIMIT)),
    )


def config(panel):
    b = t.PANELS[panel]
    cfg, _ = t.config()
    if cfg != read(t.DONE)["config"]:
        raise ValueError("Changed direct comparison")
    ids = b.verified(read(b.INPUTS))[LIMIT]
    examples = [(ids[t.m.r.live.DIRECT, q.prompt], q.answer) for q in b.questions()]
    control = [reserve.CAP, reserve.END, reserve.LIMIT]
    if (
        control != [741, [35, 6566, 1058], 24]
        or reserve.BUDGET != LIMIT
        or len(examples) != 144
        or len({tuple(p) for p, _ in examples}) != 144
        or any(p[-1:] != [34] or len(p) + LIMIT > 1024 for p, _ in examples)
    ):
        raise ValueError("Wrong long inputs")
    return {
        **cfg,
        "panel": panel,
        "prompts": digest(examples),
        "long_source": checksum(CPP),
        "control": control,
        "budget": LIMIT,
        "batch": BATCH,
    }, examples


def allowance(state, work, stop):
    if (
        state not in STATES
        or not 0 <= work <= reserve.CAP
        or (state == "limit") != (work == reserve.CAP)
        or stop != work + int(state != "limit") + len(reserve.END) * (state != "closed")
    ):
        raise ValueError("Inconsistent work boundary")
    return LIMIT - stop if state == "closed" else reserve.LIMIT


def parse(text, examples):
    lines = iter(text.splitlines())
    modes = {
        k: {"seconds": 0, "switch": 0, "scores": [], "lengths": []} for k in t.MODES
    }
    work = []
    seconds = 0
    sizes = set()
    for start in range(0, len(examples), BATCH):
        items = examples[start : start + BATCH]
        tag, offset, elapsed, size = next(lines).split()
        if tag != "WORK" or int(offset) != start or not 0 < float(elapsed) < math.inf:
            raise ValueError("Wrong work batch")
        sizes.add(int(size))
        seconds += float(elapsed)
        limits = []
        for _ in items:
            state, count, stop = next(lines).split()
            limits.append(allowance(state, int(count), int(stop)))
            work.append([state, int(count), int(stop)])
        first = {}
        original = []
        for k in (*t.MODES, "00"):
            tag, mode, elapsed, switch = next(lines).split()
            if (
                (tag, mode) != ("MODE", str(int(k, 2)))
                or not 0 <= float(switch) <= float(elapsed) < math.inf
                or not float(elapsed)
            ):
                raise ValueError("Unexpected schedule")
            lines_k = [next(lines) for _ in items]
            if k in first:
                if lines_k != original:
                    raise ValueError("Rollback disagreement")
                continue
            if k == "00":
                original = lines_k
            first[k] = []
            out = modes[k]
            out["seconds"] += float(elapsed)
            out["switch"] += float(switch)
            for (_, expected), limit, line in zip(items, limits, lines_k, strict=True):
                length, token, flag, raw = line.split()
                length, token = int(length), int(token)
                if (
                    flag not in ("0", "1")
                    or token < 0
                    or not 1 <= length <= limit
                    or (token == 2) != (flag == "1" and length == 1)
                    or (flag == "0" and (length != limit or raw != "-"))
                    or (length == 1 and raw != "-")
                ):
                    raise ValueError("Wrong response length")
                answer = (
                    "" if raw == "-" else bytes.fromhex(raw).decode(errors="replace")
                )
                out["scores"].append(t.e.classify(answer, flag == "1", expected))
                out["lengths"].append(length)
                first[k].append(token)
        if first["11"] != first["10"] or first["00"] != first["01"]:
            raise ValueError("Later settings changed first token")
    if next(lines, None) is not None or len(sizes) != 1:
        raise ValueError("Unexpected output")
    return {"work": work, "seconds": seconds, "state": sizes.pop(), "modes": modes}


def validate(data, count=144):
    if (
        len(data["work"]) != count
        or not 0 < data["seconds"] < math.inf
        or not 82944 <= data["state"] <= 84000
        or set(data["modes"]) != set(t.MODES)
        or set(data["buffers"]) != {"KV", "compute", "model"}
        or not all(0 < v < math.inf for v in data["buffers"].values())
    ):
        raise ValueError("Incomplete timed work comparison")
    limits = [allowance(*entry) for entry in data["work"]]
    for out in data["modes"].values():
        if (
            not 0 <= out["switch"] <= out["seconds"] < math.inf
            or not out["seconds"]
            or len(out["scores"]) != count
            or len(out["lengths"]) != count
            or any(
                score not in t.e.KINDS
                or not 1 <= n <= limit
                or (score == "timeout" and n != limit)
                for score, n, limit in zip(
                    out["scores"], out["lengths"], limits, strict=True
                )
            )
        ):
            raise ValueError("Invalid schedule")


def checked(panel):
    doc = read(marker(panel))
    if doc["config"] != config(panel)[0] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed timed work results")
    validate(doc["data"])
    return doc["data"]


def execute(cfg, examples, log, *, path=None, runner=None, extra_paths=()):
    if path is None:
        path = t.m.t.path(t.m.BASE)
    if checksum(path) != cfg["model"]:
        raise ValueError("Wrong starting model")
    if runner is None:
        t.build(CPP, EXE)
        runner = EXE
    text = " ".join(map(str, cfg["rows"])) + "\n" + str(len(examples)) + "\n"
    text += "".join(
        str(len(p)) + " " + " ".join(map(str, p)) + "\n" for p, _ in examples
    )
    with log.open("wb") as fp:
        proc = subprocess.run(
            [str(runner), str(path), *map(str, extra_paths)],
            input=text.encode(),
            stdout=subprocess.PIPE,
            stderr=fp,
            check=True,
        )
    data = parse(proc.stdout.decode("ascii"), examples)
    data["buffers"] = budgets(log.read_text(errors="replace"), t.m.BASE, adapter=False)
    validate(data)
    if checksum(path) != cfg["model"]:
        raise ValueError("Runtime file changed")
    return data


def run(panel):
    cfg, examples = config(panel)
    data = execute(cfg, examples, ROOT / (panel + ".log"))
    if config(panel)[0] != cfg:
        raise ValueError("Runtime inputs changed")
    write(marker(panel), {"config": cfg, "data": data, "digest": digest(data)})
    checked(panel)
    print(panel, [(k, len(t.e.pairs(v["scores"]))) for k, v in data["modes"].items()])


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
