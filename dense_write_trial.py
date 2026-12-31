"""Rerun native decodes from rescaled weights, compare endpoints and verify rollback."""

import os
import subprocess
import sys
from pathlib import Path

import dense_write_pack as pack
from binding_portable import checksum
from followups import row
from width_study import read

fit = pack.fit
t, g = fit.t, fit.g
path = t.path
RESET = "restore"
ORDER = (*fit.MODES, RESET)
DONE = fit.ROOT / "native.json"
SCRIPT = Path(__file__)


def marker(a):
    if a not in ORDER:
        raise ValueError("Unknown scale trial")
    return fit.ROOT / ("trace-" + a + ".json")


def paths(a):
    marker(a)
    return t.paths(fit.SOURCE) if a == RESET else pack.paths(a)


def config(a):
    source = t.pack.checked(fit.SOURCE)
    files = [source["model"], source["adapter"]] if a == RESET else pack.checked()[a]
    return {
        "driver": checksum(SCRIPT),
        "program": checksum(path.EXE),
        "arm": a,
        "files": files,
        "inputs": t.c.d.PIN,
        "trace": read(t.tap(fit.SOURCE))["digest"],
        "fit": read(fit.DONE)["digest"],
        "exports": read(pack.DONE)["digest"],
    }


def verify(a, cfg):
    if [checksum(q) for q in paths(a)] != cfg["files"]:
        raise ValueError("Changed deployment")


def checked(a, file=None, verify_trace=False):
    data = t.c.load(file or marker(a), config(a))
    raw = marker(a).with_suffix(".bin")
    if (
        raw.stat().st_size != 256 * path.STRIDE
        or len(data["trace"]) != 64
        or data["replays"] != 4
    ):
        raise ValueError("Incomplete capture")
    if verify_trace and checksum(raw) != data["trace"]:
        raise ValueError("Changed recording")
    if path.winners(raw, path.STRIDE, 0) != data["ids"]:
        raise ValueError("Changed vocabulary winners")
    return data


def run(a):
    dest = marker(a)
    if dest.exists():
        return checked(a, verify_trace=True)
    cfg = config(a)
    verify(a, cfg)
    path.ready()
    ids = t.c.d.inputs()[512:]
    if len(ids) != 256:
        raise ValueError("Unexpected check partition")
    req = ids + ids[::64]
    payload = (
        str(len(req))
        + "\n"
        + "".join(" ".join(map(str, [len(r), *r])) + "\n" for r in req)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(t.c.trace.v.layer_runtime.DEST)
        + os.pathsep
        + env.get("LD_LIBRARY_PATH", "")
    )
    tmp = dest.with_suffix(".partial")
    log = dest.with_suffix(".log")
    with log.open("wb") as f:
        subprocess.run(
            [path.EXE, *paths(a), tmp, "4"],
            env=env,
            stderr=f,
            input=payload,
            text=True,
            check=True,
        )
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Incomplete GPU offload")
    path.repeats(tmp, 256, path.STRIDE)
    if a == RESET:
        t.recorder().checked(t.CONTROL, fit.SOURCE)
        with (
            t.tap(fit.SOURCE).with_suffix(".bin").open("rb") as old,
            tmp.open("rb") as new,
        ):
            old.seek(path.STRIDE * 512)
            for _ in range(256):
                if old.read(path.STRIDE) != new.read(path.STRIDE):
                    raise ValueError("Native rollback failed")
    verify(a, cfg)
    results = {
        "trace": checksum(tmp),
        "ids": path.winners(tmp, path.STRIDE, 0),
        "replays": 4,
    }
    tmp.replace(dest.with_suffix(".bin"))
    t.c.save(dest, cfg, results, lambda f: checked(a, f, verify_trace=True))
    print("Verified native", a, 256, flush=True)


def analysis_cfg():
    return {
        "code": checksum(SCRIPT),
        "traces": [read(marker(k))["digest"] for k in ORDER],
        "fit": read(fit.DONE)["digest"],
        "views": checksum(Path(fit.codes.__file__)),
    }


def summarize(ids):
    base = ids[RESET]
    target = path.winners(t.c.BINARY, t.c.trace.STRIDE, 512)
    gold = g.tab.labels()[1]
    return {
        k: [
            *(
                sum(
                    x == y
                    for x, y in zip(z[i : i + 64], target[i : i + 64], strict=True)
                )
                for i in range(0, 256, 64)
            ),
            *g.tab.stats(base, z, gold)[4:7],
        ]
        for k, z in ids.items()
    }


def passes(values, stats):
    base = stats[RESET]
    chosen = stats[fit.FIT]
    return (
        all(i >= j for i, j in zip(chosen[:4], base[:4], strict=True))
        and chosen[5] == 0
        and all(
            a > max(b, c, 0)
            for a, b, c in zip(*(values[k] for k in fit.MODES), strict=True)
        )
    )


def analyzed(file=DONE):
    import math

    data = t.c.load(file, analysis_cfg())
    stats = summarize({a: checked(a)["ids"] for a in ORDER})
    values = data["improved"]
    if (
        stats != data["stats"]
        or set(values) != set(fit.MODES)
        or any(
            len(err) != 8 or not all(math.isfinite(v) and v <= 1 for v in err)
            for err in values.values()
        )
        or data["passed"] != passes(values, stats)
    ):
        raise ValueError("Changed conservation decision")
    return data


def analyze():
    import numpy as np

    if DONE.is_file():
        return analyzed()
    cfg = analysis_cfg()
    t.c.checked()
    fit.checked()
    native = {a: checked(a, verify_trace=True)["ids"] for a in ORDER}
    parent, student = fit.inputs()

    def endpoint(z):
        return z[-256:, 52][:, g.shared()].astype(float)

    ref, base = endpoint(parent), endpoint(student)
    changes = {}
    for a in ORDER:
        raw = np.memmap(
            marker(a).with_suffix(".bin"),
            mode="r",
            dtype="<f4",
            shape=(256, path.STRIDE // 4),
        )
        z = endpoint(raw[:, :-4].reshape(256, 53, g.WIDTH))
        if a == RESET:
            if not np.array_equal(base, z):
                raise ValueError("Changed replay")
        else:
            changes[a] = fit.relative(ref, base, z)
    stats = summarize(native)
    data = {"stats": stats, "improved": changes, "passed": passes(changes, stats)}
    t.c.save(DONE, cfg, data, analyzed)
    print("Rescaling", data, flush=True)


def jobs():
    from campaign import Work

    local = ("flock", ".local/action-fit.lock", "./run-block-cut")
    gpu = t.c.d.job().command[:-2]
    yield Work("write-scale", fit.DONE, (*local, "--write-scale"), (t.tap(fit.SOURCE),))
    yield Work("write-pack", pack.DONE, (*local, "--write-pack"), (fit.DONE,))
    prev = pack.DONE
    for a in ORDER:
        yield Work(
            "write-trace-" + a,
            marker(a),
            (*gpu, SCRIPT.name, a),
            (prev, pack.DONE, path.READY),
        )
        prev = marker(a)
    yield Work(
        "write-analysis",
        DONE,
        (*local, "--write-analysis", "analyze"),
        tuple(marker(a) for a in ORDER),
    )


def report():
    if not pack.DONE.is_file():
        return []
    data = fit.checked()
    pack.checked()
    u = data["edits"][fit.FIT]
    rows = []

    def append(name, values):
        for k in fit.MODES:
            rows.append(row(name, k, *(f"{v * 100:+.3f}" for v in values[k])))

    append("fixed", data["check"])
    result = []
    if DONE.is_file():
        live = analyzed()
        append("native", live["improved"])
        result = [
            "Vocabulary agreement with the wider parent on each set of 64 prefixes, followed by correct tool starts and differences from the original deployment. Reload matched the original activations and winners byte for byte.",
            "",
            "| Scale | Prompt | Half | End | Tools | Correct | Lost | Gained |",
            "|---|" + "---:|" * 7,
            *(row(a, *live["stats"][a]) for a in ORDER),
            "",
            ("Passed" if live["passed"] else "Failed")
            + " the native transfer criterion.",
            "",
        ]
    else:
        result = ["Independent generation awaits the native trajectory check.", ""]
    return [
        "**Can a different scale for each contribution reduce drift?** [Rescaling stored outputs](ACTIVATIONS.md#can-rescaling-the-outputs-of-entire-layers-preserve-a-narrowed-network). "
        + f"Fitted changes range from {min(u):+.2%} to {max(u):+.2%}. Each of the three exports occupies {pack.config()['bytes']:,} bytes with its adapter. Positive percentages indicate reductions in squared error against the wider parent on the shared coordinates after normalization. Fixed holds all later contributions unchanged and recomputes final normalization. Native runs the exported weights. The check histories informed the exploratory design.",
        "",
        "| Run | Scale | Prompt | Half | End | Tools | Prompt change | Half change | End change | Tool change |",
        "|---|---|" + "---:|" * 8,
        *rows,
        "",
        *result,
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "analyze":
            analyze()
        else:
            run(sys.argv[1])
