"""Verify reload, replies, comparison signals and rollback on CPU while the GPU is busy."""

import os
import subprocess
from functools import cache
from pathlib import Path

import dense_three_local_trial as trials
import dense_three_narrow_runner as runner
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit = runner.fit
data = trials.crossed.cases
bridge = trials.base.prior.control.t.b
logic = trials.base.prior.control.logic
ROOT = fit.ROOT / "pilot"
READY = ROOT / "restore.json"


@cache
def selection():
    idx = data.pairs(data.questions())
    return tuple(i for k, i in sorted(idx.items()) if k[1] == 0 and k[-1] == "word")


@cache
def inputs():
    items = trials.crossed.requests(trials.CROSS)
    seq = [items[i] for i in selection()]
    if len(seq) != 64 or any(x[:2] != [0, 0] for x in seq):
        raise ValueError("Bad pilot")
    return seq


def marker(a):
    if a not in fit.ORDER:
        raise ValueError("Unknown CPU trial")
    return ROOT / (a + ".json")


def config(a):
    return {
        "script": checksum(SCRIPT),
        "source": checksum(fit.SCRIPT),
        "arm": a,
        "compiled": runner.native(runner.CPU).built(),
        "inputs": digest(inputs()),
        "panel": read(data.READY)["digest"],
        "model": read(fit.READY)["digest"],
        "head": checksum(fit.head(a)),
        "parser": [checksum(Path(z.__file__)) for z in (bridge, logic)],
    }


def results(a, file=None):
    p = marker(a)
    raw, trace = p.with_suffix(".bin"), p.with_suffix(".trace")
    doc = fit.local.STORE.load(file or p, config(a))
    if doc != [checksum(raw), checksum(trace)]:
        raise ValueError("Changed CPU generation")
    seq = inputs()
    records, seconds, rss = bridge.parse(raw.read_bytes(), len(seq))
    signal = logic.verify_trace(
        list(logic.LOG.iter_unpack(trace.read_bytes())),
        bridge.d.source.repeats(len(seq)),
        seq,
    )
    if a == fit.RESET and (records, signal) != results(fit.BASE)[:2]:
        raise ValueError("CPU rollback changed")
    return records, signal, seconds, rss


def run_one(a, refs):
    path = marker(a)
    if path.exists():
        return results(a)
    spec = config(a)
    seq = inputs()
    seq = seq + [seq[i] for i in bridge.d.source.repeats(len(seq))]
    payload = (
        str(len(seq))
        + "\n"
        + "".join(" ".join(map(str, [len(row), *row])) + "\n" for row in seq)
    )
    files = (fit.MODEL, fit.side(a)) if a in fit.EDITS else fit.parent()
    ref = refs[fit.BASE if a == fit.RESET else a]
    if [checksum(p) for p in files] != [ref["model"], ref["adapter"]]:
        raise ValueError("Wrong pilot files")
    lib = bridge.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
    raw = path.with_suffix(".partial")
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "LD_LIBRARY_PATH": str(lib)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    exe = runner.native(runner.CPU).EXE
    with path.with_suffix(".log").open("wb") as log:
        subprocess.run(
            [exe, *files, raw, "4", fit.head(a)],
            env=env,
            input=payload,
            text=True,
            stderr=log,
            check=True,
        )
    dest = raw.replace(path.with_suffix(".bin"))
    trace = Path(str(raw) + ".trace").replace(path.with_suffix(".trace"))
    fit.local.STORE.save(
        path, spec, [checksum(dest), checksum(trace)], lambda p: results(a, p)
    )
    return results(a)


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    refs = fit.checked()["files"]
    for a in fit.ORDER:
        records, signal, sec, rss = run_one(a, refs)
        print(
            "Verified CPU",
            a,
            len(records),
            len(signal),
            round(sec, 2),
            round(rss, 2),
            flush=True,
        )
    for key, model in ((fit.BASE, fit.parent()[0]), (fit.BARE, fit.MODEL)):
        if checksum(model) != refs[key]["model"]:
            raise ValueError("Model changed")
    if fit.checked()["files"] != refs:
        raise ValueError("Changed adapter")


def job():
    from campaign import Work

    return Work(
        "narrow-cpu",
        READY,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (fit.READY, runner.native(runner.CPU).BUILD, data.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
