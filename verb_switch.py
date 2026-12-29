"""Run independent MCP episodes with two switchable rows in a single process."""

import asyncio
import subprocess
import time
from pathlib import Path

import capacity_live as c
import verb_rows as r
from binding_portable import checksum
from inquiry import write
from mac_core import render
from skills_probe import digest
from width_study import read

t = r.boundary.t
ROOT = r.boundary.ROOT / "schedule"
CPP = Path("verb_switch.cpp")
EXE = ROOT / "run"
TABLE = 7904160
STRIDE = 2520
MODES = {"00": "Original", "11": "Matched", "10": "First turn", "01": "Later turns"}


def marker(n, method="matched"):
    if n not in r.vote.slots.SIZES or method not in r.METHODS:
        raise ValueError("Unexpected width")
    return ROOT / (f"{n}.json" if method == "matched" else f"{n}-{method}.json")


def keys(n, method="matched"):
    return r.vote.sources(n)[0], r.key(n, method)


def job(n, method="matched"):
    from campaign import Work

    return Work(
        f"verb-switch-{n}" + ("" if method == "matched" else "-" + method),
        marker(n, method),
        (
            "flock",
            ".local/gpu.lock",
            ".local/research-tools/bin/python",
            "-u",
            "memory_watch.py",
            "verb_switch.py",
            str(n),
            *(() if method == "matched" else (method,)),
        ),
        (t.DONE, r.marker(n), *(c.marker(k, "direct") for k in keys(n, method))),
    )


def config(n, method="matched"):
    plans = [c.config(k, "direct") for k in keys(n, method)]
    if (
        set(plans[0]) != set(plans[1])
        or any(
            plans[0][k] != plans[1][k] for k in plans[0] if k not in ("role", "model")
        )
        or plans[0]["budget"] != 24
    ):
        raise ValueError("Unmatched deployment conditions")
    return {
        "width": n,
        **({} if method == "matched" else {"control": method}),
        "budget": 24,
        "batch": 12,
        "modes": list(MODES),
        "version": 1,
        "prompts": digest(plans),
        "models": [v["model"] for v in plans],
        "bytes": r.checked(n)["files"][keys(n, method)[1]]["bytes"],
        "parameters": r.checked(n)["files"][keys(n, method)[1]]["parameters"],
        "rows": r.SELECT,
        "offset": TABLE,
        "stride": STRIDE,
        "sources": [checksum(CPP), checksum(t.CPP)],
        "libs": [
            checksum(t.BIN / name)
            for name in (
                "libllama.so",
                "libggml.so",
                "libggml-base.so",
                "libggml-cuda.so",
            )
        ],
    }


def payload(cfg):
    import verb_payload

    original, edited = [
        c.m.path(k) for k in keys(cfg["width"], cfg.get("control", "matched"))
    ]
    patch = verb_payload.path(ROOT, cfg)
    if patch.is_file():
        return verb_payload.packet(original, patch.read_bytes(), cfg)
    return verb_payload.export(ROOT, original, edited, cfg)


def request(pair):
    text = render(*pair).encode()
    return str(len(text)).encode() + b"\n" + text


def parse(line):
    seq, length, first, done, raw = line.split()
    ids = tuple(map(int, seq.rstrip(",").split(",")))
    if (
        not seq.endswith(",")
        or len(ids) != int(length)
        or not 1 <= len(ids) <= 24
        or int(first) != ids[0]
        or any(not 0 <= x < 131072 for x in ids)
        or done not in ("0", "1")
        or (ids[-1] == 2) != (done == "1")
        or 2 in ids[:-1]
        or (done == "0" and (len(ids) != 24 or raw != "-"))
    ):
        raise ValueError("Invalid complete or timed-out reply")
    text = "" if raw == "-" else bytes.fromhex(raw).decode(errors="replace").strip()
    return ids, (text, len(ids), done == "1")


class Process:
    def __init__(self, worker, cfg, patch):
        self.process = worker
        self.send(patch)
        tag, n, state = self.line().split()
        if tag != "READY" or int(n) != cfg["parameters"]:
            raise ValueError("Wrong model")
        self.state = int(state)

    def send(self, data):
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def line(self):
        data = self.process.stdout.readline()
        if not data:
            raise ValueError("No response from local tool model")
        return data.decode("ascii").strip()

    def tokens(self, system, question):
        self.send(b"2\n" + request((system, question)))
        return list(map(int, self.line().split()))

    def complete(self, group, mode):
        self.send(
            f"{mode} {len(group)}\n".encode() + b"".join(request(p) for p in group)
        )
        records = [parse(self.line()) for _ in group]
        tag, seconds = self.line().split()
        if tag != "DONE" or not 0 <= float(seconds) < 1000:
            raise ValueError("Incomplete turn")
        return records, float(seconds)


class Trial:
    def __init__(self, server, mode):
        self.server = server
        self.mode = mode
        self.turns = []
        self.seconds = self.switch = 0

    def generate(self, requests, limit):
        if limit != 24 or not requests or len(self.turns) >= 3:
            raise ValueError("Changed search protocol")
        mode = self.mode[int(bool(self.turns))]
        start = time.monotonic()
        rows = []
        for i in range(0, len(requests), 12):
            values, seconds = self.server.complete(requests[i : i + 12], mode)
            self.switch += seconds
            rows.extend(values)
        self.seconds += time.monotonic() - start
        self.turns.append([item[0] for item in rows])
        return [reply for _, reply in rows]


def trial(server, mode, panels=None):
    doc, history = {}, {}
    if panels is None:
        panels = (("first", c.g.t.task.evaluate), ("second", c.g.evaluate))
    for label, evaluate in panels:
        student = Trial(server, mode)
        results = asyncio.run(evaluate(student, "direct"))
        doc[label] = {
            "rows": results,
            "seconds": student.seconds,
            "switch": student.switch,
        }
        history[label] = student.turns
    return doc, history


def compare(server, panels=None):
    trials, history = {}, {}
    for mode in (*MODES, "00"):
        if panels is None:
            result, tokens = trial(server, mode)
        else:
            result, tokens = trial(server, mode, panels)
        if mode in trials:
            if tokens != history[mode] or any(
                result[k]["rows"] != trials[mode][k]["rows"] for k in result
            ):
                raise ValueError("Restored rows changed trajectories")
            continue
        trials[mode] = result
        history[mode] = tokens
    for k in ("first", "second"):
        for a, b in (("00", "01"), ("10", "11")):
            if history[a][k][0] != history[b][k][0]:
                raise ValueError("Later timing changed first actions")
    return trials


def validate(data):
    if not 10080 <= data["state"] <= 10400 or set(data["trials"]) != set(MODES):
        raise ValueError("Unexpected row storage or schedules")
    scores = {}
    for k, v in data["trials"].items():
        if set(v) != {"first", "second"} or any(
            not 0 <= p["switch"] <= p["seconds"] for p in v.values()
        ):
            raise ValueError("Invalid catalog timings")
        raw = c.score({**v, "buffers": data["buffers"]}, {"mode": "direct"})
        scores[k] = r.vote.slots.transfer.combined(raw)
    return scores


def checked(n, method="matched"):
    doc = read(marker(n, method))
    if config(n, method) != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed command timing")
    return validate(doc["data"]), doc["data"]


def execute(cfg, file, panels=None):
    t.build(CPP, EXE)
    return run_worker(cfg, file, EXE, Process, lambda model: compare(model, panels))


def run_worker(cfg, file, executable, engine, experiment):
    n, method = cfg["width"], cfg.get("control", "matched")
    patch = payload(cfg)
    data = run_packet(cfg, file, executable, engine, experiment, patch)
    if config(n, method) != cfg or payload(cfg) != patch:
        raise ValueError("Changed model or control")
    return data


def run_packet(cfg, file, executable, engine, experiment, patch):
    n, method = cfg["width"], cfg.get("control", "matched")
    if len(patch) != 4 * STRIDE:
        raise ValueError("Incomplete row packet")
    log = file.with_suffix(".log")
    with (
        log.open("wb") as fp,
        subprocess.Popen(
            [str(executable), str(c.m.path(keys(n, method)[0]))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=fp,
        ) as worker,
    ):
        try:
            model = engine(worker, cfg, patch)
            c.g.e.pr.check_template(model)
            trials = experiment(model)
            model.send(b"-1\n")
            if model.line() != "RESTORED" or worker.wait(timeout=60) != 0:
                raise ValueError("Did not restore tied rows")
        finally:
            if worker.poll() is None:
                worker.kill()
    return {
        "trials": trials,
        "state": model.state,
        "buffers": c.g.e.buffers(log.read_text(errors="replace")),
    }


def run(n, method="matched"):
    cfg = config(n, method)
    file = marker(n, method)
    data = execute(cfg, file)
    scores = validate(data)
    write(file, {"config": cfg, "data": data, "digest": digest(data)})
    checked(n, method)
    print(n, {k: list(map(len, v)) for k, v in scores.items()})


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]), *sys.argv[2:])
