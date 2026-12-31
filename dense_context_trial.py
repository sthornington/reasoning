"""Native scores and residual streams for the one-token interventions."""

import os
import struct
import subprocess
import sys
from pathlib import Path

import dense_blend_draw as d
import dense_context_cross as x
from binding_portable import checksum
from width_study import read

g = x.gain
t = g.t
ROOT = x.ROOT
EXE = ROOT / "record"
CPP = EXE.with_suffix(".cpp")
BUILD = EXE.with_suffix(".json")
PARENT, REPAIR, DRIFT = d.PARENT, d.REPAIR, g.SOURCE
RESET = "reload"
ORDER = (PARENT, REPAIR, DRIFT, "protected", "raw", "permuted", RESET)
N = x.LOGIC + x.CARDS + 256
REPLAYS = tuple(range(0, N, 96))
REC = struct.Struct("<10f")


def source():
    text = t.c.trace.source()
    stats = "const float stats[] = {p[yes], p[no], float(best), p[best]};"
    if text.count(stats) != 1 or text.count("count <= 1024") != 1:
        raise ValueError("Unexpected native capture source")
    # Keep the original graph and all 53 native taps. Compile separately by width.
    scores = ", ".join(f"p[{i}]" for i in x.TARGETS)
    return text.replace("count <= 1024", "count <= 1536").replace(
        stats, "const float stats[] = {" + scores + ", float(best), p[best]};"
    )


def build_config():
    return {
        "driver": checksum(Path(__file__)),
        "source": x.digest(source()),
        "runner": checksum(t.path.EXE),
    }


def exe(a):
    return EXE.with_name("record-" + ("wide" if a == PARENT else "narrow"))


def built(file=BUILD):
    info = t.c.load(file, build_config())
    for a in (PARENT, DRIFT):
        if checksum(exe(a)) != info[a]:
            raise ValueError("Changed native probe")
    return info


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    info = {}
    for name, w in ((PARENT, 3072), (DRIFT, 2816)):
        code = source().replace(
            "constexpr int dim = 3072,", f"constexpr int dim = {w},"
        )
        code = code.replace(
            "llama_model_n_layer(model) == 26",
            "llama_model_n_layer(model) == 26 && llama_model_n_embd(model)==dim",
        )
        CPP.write_text(code)
        t.c.trace.v.runner.BUILD.build(CPP, exe(name))
        info[name] = checksum(exe(name))
    t.c.save(BUILD, build_config(), info, built)


def marker(a):
    if a not in ORDER:
        raise ValueError("Invalid intervention")
    return ROOT / (a + ".json")


def deployment(a, verify=False):
    marker(a)
    key = DRIFT if a in (*g.ARMS, RESET) else a
    pack, paths = d.deploy(d.KEY, key)
    values = [pack["model"], pack["adapter"]]
    if a in g.ARMS:
        values[0] = g.checked(DRIFT)["files"][a]
        paths = (g.model(DRIFT, a), paths[1])
    if verify and [checksum(p) for p in paths] != values:
        raise ValueError("Changed weights")
    return values, paths


def config(a):
    return {
        "files": deployment(a)[0],
        "code": built(),
        "inputs": read(x.READY)["digest"],
        "check": t.c.d.PIN,
        "case": a,
    }


def stride(a):
    return 4 * 53 * (3072 if a == PARENT else 2816) + REC.size


def decode(file, a):
    import math

    width = stride(a)
    if file.stat().st_size != (N + len(REPLAYS)) * width:
        raise ValueError("Incomplete native trace")
    scores = []
    with file.open("rb") as f:
        for i in range(N):
            f.seek((i + 1) * width - REC.size)
            z = list(REC.unpack(f.read(REC.size)))
            if (
                not all(math.isfinite(v) for v in z)
                or z[-2] not in range(131072)
                or z[-2] in x.TARGETS[4:6]
            ):
                raise ValueError("Invalid scores")
            if max(z[:4] + z[6:8]) > z[-1]:
                raise ValueError("Invalid unconstrained maximum")
            scores.append(z)
        for i, j in enumerate(REPLAYS):
            f.seek(j * width)
            old = f.read(width)
            f.seek((N + i) * width)
            if f.read(width) != old:
                raise ValueError("Changed replay")
    return scores


def winner(z):
    return t.path.winner(z[4:6] + z[-2:])


def checked(a, file=None, verify=False):
    data = t.c.load(file or marker(a), config(a))
    raw = marker(a).with_suffix(".bin")
    if raw.stat().st_size != (N + len(REPLAYS)) * stride(a) or len(data["rows"]) != N:
        raise ValueError("Incomplete measurement")
    if verify and (data["rows"] != decode(raw, a) or data["trace"] != checksum(raw)):
        raise ValueError("Trace mismatch")
    if a in (DRIFT, RESET) and (
        list(map(winner, data["rows"][-256:])) != g.checked(DRIFT)["winners"]["native"]
    ):
        raise ValueError("Failed original native check")
    if a == RESET and data != checked(DRIFT):
        raise ValueError("Rollback failed")
    return data


def run(a):
    dest = marker(a)
    if dest.exists():
        return checked(a, verify=True)
    cfg = config(a)
    _, files = deployment(a, verify=True)
    rows = x.checked() + t.c.d.inputs()[512:]
    if len(rows) != N:
        raise ValueError("Expected all historical checks")
    rows += [rows[i] for i in REPLAYS]
    payload = (
        str(len(rows))
        + "\n"
        + "".join(" ".join(map(str, [len(r), *r])) + "\n" for r in rows)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(t.c.trace.v.layer_runtime.DEST)
        + os.pathsep
        + env.get("LD_LIBRARY_PATH", "")
    )
    log = dest.with_suffix(".log")
    tmp = dest.with_suffix(".partial")
    with log.open("wb") as out:
        subprocess.run(
            [exe(a), *files, tmp, "4"],
            env=env,
            stderr=out,
            input=payload,
            text=True,
            check=True,
        )
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Incomplete offload")
    data = {"rows": decode(tmp, a), "trace": checksum(tmp)}
    deployment(a, verify=True)
    tmp.replace(dest.with_suffix(".bin"))
    t.c.save(dest, cfg, data, lambda f: checked(a, f, verify=True))
    print("Checked native", a, N, "replays", len(REPLAYS), flush=True)


def jobs():
    from campaign import Work

    host = ("flock", ".local/action-fit.lock")
    gpu = t.c.d.job().command[:-2]
    script = Path(__file__).name
    yield Work(
        "context-encode",
        x.READY,
        (*host, "./run-block-cut", "--context-cross"),
        (g.marker(DRIFT),),
    )
    yield Work(
        "context-compile",
        BUILD,
        (*host, "python3", "-B", script, "build"),
        (x.READY, t.path.READY),
    )
    prev = BUILD
    for a in ORDER:
        yield Work(
            "context-" + a,
            marker(a),
            (*gpu, script, a),
            (prev, x.READY, d.FROZEN, g.marker(DRIFT)),
        )
        prev = marker(a)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
