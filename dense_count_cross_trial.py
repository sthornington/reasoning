"""Unassisted GGUF count and direct choices on frozen puzzles and unrelated guards."""

import os
import subprocess
import sys
import time
from pathlib import Path

import dense_count_rows as fit
from binding_portable import checksum
from width_study import read

h, p, t, c = fit.study, fit.p, fit.t, fit.c
BEFORE, RESET = "base", "restore"
ORDER = (BEFORE, *fit.MODES, RESET)
SCRIPT = Path(__file__)


def marker(a, m):
    if m not in ORDER:
        raise ValueError("Unregistered variant")
    return fit.marker(a).with_name(m + ".json")


def deploy(a, m, verify=False):
    marker(a, m)
    names, (model, adapter) = p.deployment(a)
    budget, _ = p.d.deploy(p.d.KEY, a)
    if m in fit.MODES:
        saved = fit.checked(a)["saved"][m]
        adapter = fit.path(a, m)
        names = [names[0], saved["hash"]]
        budget["parameters"] += saved["parameters"]
    if verify and (checksum(model) != names[0] or checksum(adapter) != names[1]):
        raise ValueError("Changed deployment")
    return (
        (model, adapter),
        names,
        budget["parameters"],
        model.stat().st_size + adapter.stat().st_size,
    )


def config(a, m):
    _, ids, n, size = deploy(a, m)
    return {
        "source": checksum(SCRIPT),
        "arm": m,
        "layout": a,
        "files": ids,
        "parameters": n,
        "bytes": size,
        "runner": p.built(),
        "inputs": read(h.READY)["digest"],
        "trace": read(p.marker(a))["digest"],
        "fit": read(fit.marker(a))["digest"],
    }


def checked(a, m, file=None, verify=False):
    dest = marker(a, m)
    data = c.load(file or dest, config(a, m))
    raw = dest.with_suffix(".bin")
    if (
        raw.stat().st_size != (p.N + len(p.REPLAYS)) * p.stride(a)
        or len(data["rows"]) != p.N
        or len(data["trace"]) != 64
        or not 0 < data["seconds"] < 86400
    ):
        raise ValueError("Missing count evidence")
    if verify and (p.decode(raw, a) != data["rows"] or checksum(raw) != data["trace"]):
        raise ValueError("Changed native evidence")
    if m == BEFORE:
        ref = p.checked(a)["rows"]
        if data["rows"][768:] != ref[:192] + ref[-256:]:
            raise ValueError("Reused examples changed")
    if m == RESET:
        other = checked(a, BEFORE)
        if data["trace"] != other["trace"] or data["rows"] != other["rows"]:
            raise ValueError("Rollback failed")
    return data


def execute(a, paths, items, exe, out, head="", extra=()):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    payload = (
        head
        + str(len(items))
        + "\n"
        + "".join(" ".join(map(str, [len(v), *v])) + "\n" for v in items)
    )
    tmp = out.with_suffix(".partial")
    log = out.with_suffix(".log")
    start = time.monotonic()
    with log.open("wb") as f:
        subprocess.run(
            [exe, *paths, tmp, "4", *extra],
            env=env,
            input=payload,
            stderr=f,
            text=True,
            check=True,
        )
    duration = time.monotonic() - start
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Missing GPU layers")
    return tmp, duration


def run(a, m):
    dest = marker(a, m)
    if dest.is_file():
        return checked(a, m, verify=True)
    cfg = config(a, m)
    paths = deploy(a, m, verify=True)[0]
    seq = h.inputs()
    tmp, seconds = execute(a, paths, seq + [seq[i] for i in p.REPLAYS], p.exe(a), dest)
    data = {"rows": p.decode(tmp, a), "trace": checksum(tmp), "seconds": seconds}
    deploy(a, m, verify=True)
    tmp.replace(dest.with_suffix(".bin"))
    c.save(dest, cfg, data, lambda f: checked(a, m, f, verify=True))
    print("Verified whole-vocabulary choices", a, m, p.N, flush=True)


def prepare():
    from campaign import Work

    local = ("flock", ".local/action-fit.lock", "./run-block-cut")
    yield Work("count-cross-inputs", h.READY, (*local, "--count-cross"), (p.x.READY,))
    for a in h.PARENTS:
        yield Work(
            "count-rows-" + a,
            fit.marker(a),
            (*local, "--count-rows", a),
            (h.READY, p.marker(a), fit.tap(a)),
        )


def jobs(a):
    from campaign import Work

    gpu = t.c.d.job().command[:-2]
    previous = fit.marker(a)
    for m in ORDER:
        requirements = tuple(
            dict.fromkeys((previous, fit.marker(a), p.marker(a), h.READY, p.BUILD))
        )
        yield Work(
            "count-cross-" + a + "-" + m,
            marker(a, m),
            (*gpu, SCRIPT.name, a, m),
            requirements,
        )
        previous = marker(a, m)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
