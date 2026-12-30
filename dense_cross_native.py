"""Collect aligned branches, then use supplied activation differences in a separate pass."""

import math
import subprocess
from pathlib import Path
from time import monotonic

import dense_cross_cases as cases
from binding_portable import checksum
from skills_probe import digest
from width_study import read

n = cases.narrow
a = n.a
ROOT = cases.ROOT
EXE = ROOT / "intervene"
WIDE = "wide"
SMALL = "compact"
DEPTH = 26
DIM = 3072
SPAN = DEPTH * DIM
WIDTHS = tuple(n.widths.parent(n.widths.SMALL)["widths"])


def sources():
    head, body, _ = n.sources()
    population = f"{n.SIZE}ULL"
    if (
        body.count(population) != 1
        or body.count("(26-drop)") != 1
        or sum(WIDTHS) != len(WIDTHS) * 8448 - (3244981248 - n.SIZE) // (3 * DIM)
    ):
        raise ValueError("Different network definitions")
    body = body.replace(population, "(drop ? 2324855808ULL : 3244981248ULL)").replace(
        "(26-drop)", "26"
    )
    cpp = (
        Path("dense_cross.cpp")
        .read_text()
        .replace("COMPACT_WIDTHS", ",".join(map(str, WIDTHS)))
    )
    return head, body, cpp


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, src in zip(
        ("network_head.h", "network_body.h", "intervene.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(src)
    a.t.c.b.v.t.build(ROOT / "intervene.cpp", EXE)


def model(k):
    return {WIDE: a.t.model(a.t.BASE), SMALL: n.MODEL}[k]


def config(k):
    return {
        "source": digest(sources()),
        "exe": checksum(EXE),
        "driver": checksum(Path(__file__)),
        "runtime": n.config()["variable_width"],
        "libraries": a.config()["libs"],
        "width": k,
        "model": read(cases.SEAL)[k],
        "columns": list(WIDTHS),
    }


def payload(rows, sites):
    payload = (" ".join(map(str, (len(rows), len(sites), *sites))) + "\n").encode()
    for item in rows:
        if isinstance(item, cases.Item):
            payload += a.t.c.b.v.request((cases.SYSTEM, item.prompt))
        else:
            payload += (f"{-len(item)}\n" + " ".join(map(str, item)) + "\n").encode()
    return payload


def execute(k, rows, sites, file, label, cpu=False):
    env = n.environment()
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    log = ROOT / (label + ".log")
    start = monotonic()
    with log.open("wb") as stream:
        raw = subprocess.check_output(
            [EXE, model(k), file, k, "cpu" if cpu else "gpu"],
            input=payload(rows, sites),
            stderr=stream,
            env=env,
        )
    elapsed = monotonic() - start
    if not cpu and b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Expected GPU execution")
    result = decode(raw, len(rows), len(sites))
    if file.stat().st_size != len(rows) * 4 * (
        len(sites) * DIM if sites else stride(k)
    ):
        raise ValueError("Incorrect trace or intervention length")
    return {"rows": result, "seconds": elapsed}


def stride(k):
    if k not in (WIDE, SMALL):
        raise ValueError("Invalid width")
    return SPAN + (sum(WIDTHS) if k == SMALL else 0)


def decode(raw, n, m):
    out = [[] for _ in range(n)]
    seq = ((i, j) for i in range(n) for j in range(-1, m))
    for (i, j), line in zip(seq, raw.splitlines(), strict=True):
        r, col, length, top, y, z = line.split()
        values = [int(length), int(top), float(y), float(z)]
        if (
            (i, j) != (int(r), int(col))
            or not 0 < values[0] <= 512
            or not 0 <= values[1] < 131072
            or not all(map(math.isfinite, values[2:]))
            or (out[i] and values[0] != out[i][0][0])
        ):
            raise ValueError("Invalid causal measurements")
        out[i].append(values)
    return out


def smoke():
    build()
    rows = cases.items(cases.FIT)[:1]
    for k in (WIDE, SMALL):
        file = ROOT / (k + "-smoke.bin")
        observer = execute(k, rows, (), file, k + "-smoke", True)
        if k == SMALL:
            file.write_bytes(bytes(3 * DIM * 4))
            patched = execute(k, rows, (0, 17, 25), file, k + "-replay", True)
            if patched["rows"][0] != observer["rows"][0] * 4:
                raise ValueError("Identity mismatch across launches")
        file.unlink()
        print(k, "verified", flush=True)


if __name__ == "__main__":
    smoke()
