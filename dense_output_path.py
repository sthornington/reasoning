"""Check for overcorrection when all layers and the frozen tool adapter run together."""

import sys

import dense_output_trial as o
from binding_portable import checksum
from inquiry import write
from width_study import read

f, stack = o.fit, o.stack
d, trace = f.d, f.f.native
ROOT = f.ROOT / "paths"
PARENT = d.ORIGINAL
ZERO = stack.ZERO
RESET = "repeat-zero"
ORDER = (PARENT, ZERO, f.STATE, f.BRANCH, f.OPPOSITE, f.SHUFFLE, RESET)
DONE = ROOT / "effects.json"


def marker(k):
    if k not in ORDER:
        raise ValueError("Unknown path")
    return ROOT / (k + ".json")


def binary(k):
    return marker(k).with_suffix(".bin")


def adapter(k):
    return ZERO if k in (PARENT, RESET) else k


def config(k):
    marker(k)
    if trace.SRC.read_text() != trace.source():
        raise ValueError("Changed native probe")
    return {
        "version": 1,
        "name": k,
        "model": d.WEIGHTS if k == PARENT else d.packed()["model"],
        "adapter": read(stack.DONE)["files"][adapter(k)]["sha256"],
        "source": checksum(trace.SRC),
        "exe": checksum(trace.EXE),
        "runtime": o.t.search.c.m.runtime.checked(),
        "inputs": d.PIN,
        "start": 512,
    }


def checked(k, file=None):
    doc = read(file or marker(k))
    if (
        doc["config"] != config(k)
        or binary(k).stat().st_size != 256 * trace.STRIDE
        or checksum(binary(k)) != doc["sha256"]
        or (k == RESET and doc["sha256"] != checked(ZERO)["sha256"])
    ):
        raise ValueError("Changed capture or failed rollback")
    return doc


def capture(k):
    if marker(k).exists():
        checked(k)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    stack.records()
    cfg = config(k)
    path = stack.path(adapter(k))
    d.capture_file(
        d.model(PARENT if k == PARENT else d.PACKED),
        cfg["model"],
        d.inputs(),
        binary(k),
        adapter=path,
        held=True,
    )
    if checksum(path) != cfg["adapter"] or config(k) != cfg:
        raise ValueError("Changed adapter")
    temp = marker(k).with_suffix(".pending")
    write(temp, {"config": cfg, "sha256": checksum(binary(k))})
    checked(k, temp)
    temp.replace(marker(k))
    print("Captured", k, "and verified four repeats", flush=True)


def jobs():
    from campaign import Work

    for i, k in enumerate(ORDER):
        deps = [stack.DONE, o.marker(o.RESET, "tools")]
        if i:
            deps.append(marker(ORDER[i - 1]))
        yield Work(
            "down-path-" + k,
            marker(k),
            (*d.job().command[:-2], "dense_output_path.py", k),
            tuple(deps),
        )
    yield Work(
        "down-path-summary",
        DONE,
        ("./torch-run", "dense_output_path.py", "measure"),
        (marker(RESET),),
    )


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        import dense_output_effect

        dense_output_effect.run()
    else:
        capture(sys.argv[1])
