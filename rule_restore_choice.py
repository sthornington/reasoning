"""Measure whether better internal differences change the deployed output."""

import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

import rule_restore_center as screen
import rule_restore_replay as replay
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

c = screen.c
trace = c.trace
ARMS = ("span2", "plus13", "plus17")
MODES = ("center68", "rotate68")
CASES = ("donor", "base", "phase", "both", *MODES)
TEST = ("Fourth", "Fifth")


def root(k):
    if k not in ARMS:
        raise ValueError("Not selected")
    return c.root(k) / "choice"


def marker(k, export=False):
    return root(k) / ("adapters.json" if export else "outcomes.json")


def job(k, export=False):
    from campaign import Work

    if export:
        return Work(
            "rule-choice-export-" + k,
            marker(k, True),
            ("./torch-run", "rule_restore_choice.py", k, "export"),
            (screen.marker(k),),
        )
    return Work(
        "rule-choice-test-" + k,
        marker(k),
        (*trace.job(k).command[:-2], "rule_restore_choice.py", k),
        (marker(k, True), replay.marker(k, replay.pair)),
    )


def path(k, mode):
    if mode in MODES:
        return root(k) / (mode + ".gguf")
    provider = {"phase": c.fit, "both": c.pair}[mode]
    return provider.path(k + "-" + mode)


def input_config(k):
    return {
        "version": 1,
        "screen": digest(read(screen.marker(k))),
        "treatments": list(MODES),
    }


def adapters(k):
    doc = read(marker(k, True))
    files = doc["files"]
    parent = c.pair.checked(k + "-both")[k + "-both"]
    if (
        not screen.selected(screen.checked(k))
        or doc["config"] != input_config(k)
        or set(files) != set(MODES)
        or digest(files) != doc["digest"]
        or len({v["sha256"] for v in files.values()}) != len(files)
    ):
        raise ValueError("Changed selection or adapter")
    for m, v in files.items():
        if (
            v["bytes"] != parent["bytes"]
            or v["bytes"] != path(k, m).stat().st_size
            or checksum(path(k, m)) != v["sha256"]
            or not 0 <= v["error"] < 0.001
        ):
            raise ValueError("Changed export")
    return files


def export(k):
    os.environ["OPENBLAS_NUM_THREADS"] = "3"
    os.environ["OMP_NUM_THREADS"] = "3"
    import numpy as np
    import torch

    import down_lora

    cfg = input_config(k)
    expected = screen.checked(k)
    if not screen.selected(expected):
        raise ValueError("Screen failed")
    root(k).mkdir(exist_ok=True, parents=True)
    models, data, dx, dy = screen.compute(k)
    gg = c.fit.chain.base.bit_tensors.library()
    files = {}
    for m in MODES:
        a, b = models[m]
        scale = np.sqrt(np.linalg.norm(b, axis=0) / np.linalg.norm(a, axis=0))
        pair = (
            torch.from_numpy((a * scale).T.copy()).half(),
            torch.from_numpy(b / scale).half(),
        )
        down_lora.export(
            gg, path(k, m), [pair], layers=[trace.checked(k)["layer"]], alpha=c.fit.RANK
        )
        aa, bb = c.parts.factors(gg, path(k, m))
        diff = (dx @ aa) @ bb.T
        offset = 0
        errors = []
        for p in screen.PANELS:
            end = offset + c.SIZES[p]
            actual = c.contrast(dy[offset:end], diff[offset:end])[:2]
            for observed in (actual, data[p][m][:2]):
                errors.extend(
                    abs(x - y)
                    for x, y in zip(observed, expected[p][m][:2], strict=True)
                )
            offset = end
        if not all(0 <= v < 0.001 for v in errors) or offset != len(dx):
            raise ValueError("Lost effect at export")
        files[m] = {
            "error": max(errors),
            "bytes": path(k, m).stat().st_size,
            "sha256": checksum(path(k, m)),
        }
    write(marker(k, True), {"config": cfg, "files": files, "digest": digest(files)})
    print("Verified", k, max(v["error"] for v in adapters(k).values()), flush=True)


def inputs():
    rows = []
    for p in TEST:
        bench = c.r.PANELS[p]
        ids = c.r.transfer.reference(p, bench, 768)
        prompts = c.r.b.g.panel_prompts(bench)
        qs = bench.questions()
        for i in sorted(ids):
            for j in (2 * i, 2 * i + 1):
                _, seq, names = prompts[j]
                a, b = [c.r.model.NAMES[v] for v in names[:2]]
                if a != c.r.model.NAMES[c.r.b.m.r.NAMES.index(qs[j].answer)] or a == b:
                    raise ValueError("Wrong candidate tokens")
                rows.append((a, b, seq))
    expected = [q[2] for q in c.cases()][112:340]
    if len(rows) != 228 or [q[2] for q in rows] != expected:
        raise ValueError("Changed cases")
    return rows


def sources():
    return (*replay.sources()[:2], Path("rule_restore_choice.cpp").read_text())


def config(k, rows):
    return {
        "version": 1,
        "cases": digest(rows),
        "adapters": digest(read(marker(k, True))),
        "code": digest(sources()),
        "reference": digest(read(replay.marker(k, c.pair))),
    }


def parse(text):
    lines = iter(text.splitlines())
    data = {}
    for i, key in enumerate(CASES):
        rows = []
        for j in range(228):
            step, index, a, b, value = next(lines, "").split()
            if (int(step), int(index)) != (i, j):
                raise ValueError("Misordered predictions")
            rows.append([int(a), int(b), float(value)])
        data[key] = rows
    if next(lines, None) != "RESTORED" or next(lines, None) is not None:
        raise ValueError("Incomplete rollback")
    return data


def summary(data):
    if set(data) != set(CASES):
        raise ValueError("Missing method")
    out = {}
    for k, rows in data.items():
        if len(rows) != 228 or any(
            a not in (0, 1)
            or b not in (0, 1)
            or a + b > 1
            or not math.isfinite(v)
            or (a and v < 0)
            or (b and v > 0)
            for a, b, v in rows
        ):
            raise ValueError("Bad comparison")
        out[k] = {}
        start = 0
        for p in TEST:
            n = c.SIZES[p]
            current = rows[start : start + 2 * n]
            out[k][p] = (
                {
                    i
                    for i in range(n)
                    if min(current[2 * i][2], current[2 * i + 1][2]) > 0
                },
                {i for i in range(n) if current[2 * i][0] and current[2 * i + 1][0]},
                mean(v[2] for v in current),
            )
            start += 2 * n
    return out


def checked(k):
    adapters(k)
    doc = read(marker(k))
    if doc["config"] != config(k, inputs()) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed output")
    return summary(doc["data"])


def run(k):
    rows = inputs()
    cfg = config(k, rows)
    control = trace.control(k)
    paths = [trace.trial.study(z).path(z) for z in (trace.DONORS[k], k)]

    def verify():
        adapters(k)
        replay.checked(k, c.pair)
        if cfg != config(k, rows) or any(
            checksum(p) != control[f]
            for p, f in zip(paths, ("donor", "recipient"), strict=True)
        ):
            raise ValueError("Deployment changed")

    verify()
    for filename, source in zip(
        ("network_head.h", "network_body.h", "probe.cpp"), sources(), strict=True
    ):
        (root(k) / filename).write_text(source)
    exe = root(k) / "probe"
    c.r.test.t.build(root(k) / "probe.cpp", exe)
    payload = "".join(
        " ".join(map(str, (a, b, len(seq), *seq))) + "\n" for a, b, seq in rows
    )
    with (root(k) / "decoder.log").open("w") as log:
        result = subprocess.run(
            [exe, *paths, str(len(control["after"])), *(path(k, m) for m in CASES[2:])],
            text=True,
            input=payload,
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    verify()
    data = parse(result.stdout)
    summary(data)
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    print(
        "Verified",
        k,
        [(m, [len(q[0]) for q in v.values()]) for m, v in checked(k).items()],
    )


if __name__ == "__main__":
    if sys.argv[-1] == "export":
        for key in sys.argv[1:-1]:
            export(key)
    else:
        run(sys.argv[1])
