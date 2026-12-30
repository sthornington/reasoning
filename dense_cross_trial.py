"""Independent native decisions with a reloaded weight file and no donor."""

import os
import subprocess
import sys
from pathlib import Path
from time import monotonic

import dense_cross_fit as fit
from binding_portable import checksum
from width_study import read

study, net = fit.study, fit.net
cases = net.cases
ROOT = fit.ROOT / "deployed"
WIDE, SMALL, RESET = net.WIDE, net.SMALL, "reopen"
ORDER = (WIDE, SMALL, *fit.ARMS, RESET)


def marker(k):
    if k not in ORDER:
        raise ValueError("Unknown file")
    return ROOT / (k + ".json")


def width(k):
    marker(k)
    return WIDE if k == WIDE else SMALL


def adapter(k):
    marker(k)
    return fit.path(k) if k in fit.ARMS else None


def exe(k):
    return net.a.EXE if width(k) == WIDE else net.n.EXE


def items():
    return [x for split in cases.SPLITS for x in cases.items(split)]


def config(k):
    key = width(k)
    data = fit.checked()
    return {
        "source": checksum(Path(__file__)),
        "deployment": net.config(key),
        "exe": checksum(exe(k)),
        "file": k,
        "adapter": data["files"][k]["sha256"] if k in fit.ARMS else None,
        "fit": read(fit.DONE)["digest"],
        "cases": read(cases.SEAL)["splits"],
    }


def checked(k, file=None):
    data = study.load(file or marker(k), config(k))
    rows = data["rows"]
    if len(rows) != len(items()) or not 0 < data["seconds"] < 1e6:
        raise ValueError("Invalid trial size")
    if k == RESET and rows != checked(SMALL)["rows"]:
        raise ValueError("Different scores after rollback")
    lengths = []
    for split in (cases.FIT, cases.CHECK):
        capture = read(study.marker(split, "capture"))["data"][width(k)]["rows"]
        lengths.extend(z[0][0] for z in capture)
    if lengths != [z[0] for z in rows[: len(lengths)]]:
        raise ValueError("Probe tokenization changed")
    if k != WIDE and [z[0] for z in rows] != [
        z[0] for z in read(marker(WIDE))["data"]["rows"]
    ]:
        raise ValueError("Different inputs between widths")
    return data


def run(k):
    dest = marker(k)
    if dest.exists():
        checked(k)
        return
    cfg = config(k)
    ROOT.mkdir(parents=True, exist_ok=True)
    model = net.model(width(k))
    if checksum(model) != cfg["deployment"]["model"]:
        raise ValueError("Different checkpoint")
    rows = items()
    payload = net.payload(rows, [])
    # The capture program expects a literal keep flag in the second field.
    if not payload.startswith(f"{len(rows)} 0\n".encode()):
        raise ValueError("Bad request")
    log = dest.with_suffix(".log")
    empty = dest.with_suffix(".empty")
    env = net.n.environment() if width(k) == SMALL else os.environ.copy()
    start = monotonic()
    with log.open("wb") as stream:
        raw = subprocess.check_output(
            [exe(k), model, adapter(k) or "none", empty, "gpu"],
            input=payload,
            stderr=stream,
            env=env,
        )
    data = {"seconds": monotonic() - start, "rows": net.a.decode(raw, len(rows))}
    if empty.stat().st_size or b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Wrong probe")
    empty.unlink()
    if checksum(model) != cfg["deployment"]["model"] or cfg != config(k):
        raise ValueError("Changed trial")
    study.save(dest, cfg, data, lambda f: checked(k, f))
    print("Verified", k, len(rows), "independent decisions", flush=True)


def jobs():
    from campaign import Work

    yield fit.job()
    prev = fit.DONE
    for k in ORDER:
        yield Work(
            "cross-trial-" + k,
            marker(k),
            (*net.n.job().command[:-1], "dense_cross_trial.py", k),
            (fit.DONE, prev) if prev != fit.DONE else (prev,),
        )
        prev = marker(k)


if __name__ == "__main__":
    run(sys.argv[1])
