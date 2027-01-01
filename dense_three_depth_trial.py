"""Compare shorter dense students on the same single-prompt decoder."""

import os
import subprocess
import sys
import time
from pathlib import Path

import dense_three_depth as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, b, j = f.c, f.b, f.j
SCRIPT = Path(__file__)
ROOT = f.ROOT
BUILD = ROOT / "build.json"
ORIGINAL, RESET = "original", "restore"
ORDER = (ORIGINAL, "keep4", "cost4", "zero4", "keep7", "cost7", "zero7", RESET)


def program(count):
    source = b.CPP.read_text()
    if (
        count not in f.COUNTS
        or source.count("llama_model_n_layer(model) == 26") != 1
        or source.count("l_out-25") != 1
    ):
        raise ValueError("Changed layers")
    return source.replace(
        "llama_model_n_layer(model) == 26",
        f"llama_model_n_layer(model) == {26 - count}",
    ).replace("l_out-25", f"l_out-{25 - count}")


def binary(count):
    return ROOT / ("native" + str(count))


def spec():
    return {
        "runner": b.built(),
        "depth": checksum(f.SCRIPT),
        "driver": checksum(SCRIPT),
        "source": [digest(program(n)) for n in f.COUNTS],
    }


def built(file=BUILD):
    doc = j.c.load(file, spec())
    for n in f.COUNTS:
        if (
            binary(n).with_suffix(".cpp").read_text() != program(n)
            or checksum(binary(n)) != doc[str(n)]
        ):
            raise ValueError("Changed native bridge")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = spec()
    doc = {}
    for n in f.COUNTS:
        exe = binary(n)
        cpp = exe.with_suffix(".cpp")
        cpp.write_text(program(n))
        b.d.source.f.d.h.stage().z.RUNNER.build(cpp, exe)
        doc[str(n)] = checksum(exe)
    j.c.save(BUILD, cfg, doc, built)


def marker(name):
    if name not in ORDER:
        raise ValueError("Unknown depth")
    return ROOT / ("test-" + name + ".json")


def deployment(name):
    marker(name)
    if name in (ORIGINAL, RESET):
        _, ref, paths = c.deployment(c.BOTH)
        return 0, ref, paths, b.MAIN
    key = name.replace("zero", "keep")
    return (
        f.ARMS[key],
        f.checked()[key]["ref"],
        f.paths(key),
        b.MID if name.startswith("zero") else b.MAIN,
    )


def config(name):
    n, ref, _, vector = deployment(name)
    return {
        "runner": built(),
        "arm": name,
        "removed": n,
        "weights": ref,
        "vector": b.checked_files()["vectors"][vector],
        "original": read(c.marker(c.BOTH))["digest"],
        "sequences": digest(c.test_ids()),
        "cut": read(f.READY)["digest"],
    }


def checked(name, file=None):
    path = marker(name)
    doc = j.c.load(file or path, config(name))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed depth test")
    result = b.parse(raw.read_bytes(), len(c.test_ids()))
    if name in (ORIGINAL, RESET) and result[0] != c.checked(c.BOTH)[0]:
        raise ValueError("Rollback mismatch")
    return result


def execute(n, paths, seq, exe, path, vector):
    native = b.d.source.f.v.c.base.native
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(native.c.trace.v.layer_runtime.DEST)
        + os.pathsep
        + env.get("LD_LIBRARY_PATH", "")
    )
    payload = (
        str(len(seq))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in seq)
    )
    tmp, log = path.with_suffix(".partial"), path.with_suffix(".log")
    start = time.monotonic()
    with log.open("wb") as out:
        subprocess.run(
            [exe, *paths, tmp, "4", vector],
            env=env,
            input=payload,
            text=True,
            stderr=out,
            check=True,
        )
    seconds = time.monotonic() - start
    if f"offloaded {27 - n}/{27 - n} layers to GPU" not in log.read_text(
        errors="replace"
    ):
        raise ValueError("Missing GPU layers")
    return tmp, seconds


def run(name):
    path = marker(name)
    if path.exists():
        return checked(name)
    cfg = config(name)
    n, ref, paths, vector = deployment(name)
    verify = c.tr.r.t.a.verify
    verify(ref, paths)
    seq = c.test_ids()
    raw, sec = execute(
        n,
        paths,
        seq + [seq[i] for i in b.d.source.repeats(len(seq))],
        binary(n) if n else b.EXE,
        path,
        b.vector(vector),
    )
    verify(ref, paths)
    doc = {"seconds": sec, "sha": checksum(raw)}
    raw.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda file: checked(name, file))
    print("Verified depth", name, 26 - n, len(seq), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield f.job()
    yield Work(
        "three-depth-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (b.BUILD,),
    )
    deps = [f.READY, BUILD, c.marker(c.RESTORE)]
    for name in ORDER:
        path = marker(name)
        yield Work(
            "three-depth-" + name,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, name),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
