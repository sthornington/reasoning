"""Compare the GGUF update on actual, matching and opposite BF16 activations."""

import subprocess
from functools import cache
from pathlib import Path

import dense_reasoning_lattice_eval as runtime
import dense_reasoning_swap_ids as ids
import rule_timed
from binding_portable import checksum
from width_study import read

b, r, root = ids.b, ids.r, ids.ROOT
SCRIPT = Path(__file__)
CPP = SCRIPT.with_suffix(".cpp")
EXE = root / "observe"
DONE = root / "measured.json"
BASE, GUIDED = ARMS = (runtime.BASE, runtime.pack.GUIDED)
ROWS = 96
DIM = 3072
COUNT = r.WIDTH + 3 * (DIM + 4)


def file(arm):
    if arm not in ARMS:
        raise ValueError("Unknown file")
    return root / (arm + ".bin")


@cache
def config():
    ids.checked()
    models = {}
    for arm in ARMS:
        one, two = [runtime.checked(arm, panel) for panel in runtime.test.PANELS]
        if one["model"] != two["model"]:
            raise ValueError("Deployment changed")
        models[arm] = one["model"]
    return {
        "source": [checksum(p) for p in (CPP, SCRIPT, Path(rule_timed.__file__))],
        "models": models,
        "activation": read(ids.trace.DONE)["digest"],
        "tokens": read(ids.DONE)["digest"],
        "runtime": runtime.config(BASE, runtime.test.INITIAL)["native"]["runtime"],
    }


def checked(source=None):
    doc = b.ref.STORE.load(source or DONE, config())
    if doc != {
        "program": checksum(EXE),
        "records": {k: checksum(file(k)) for k in ARMS},
    } or any(file(k).stat().st_size != COUNT * 4 * ROWS for k in ARMS):
        raise ValueError("Unexpected diagnostic data")
    return doc


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    rule_timed.build(CPP, EXE)
    rows = ids.checked()
    prompts = "".join(
        " ".join(map(str, [len(seq), *seq, a, b])) + "\n" for seq, a, b in rows
    )
    for arm in ARMS:
        with runtime.temporary_model(arm) as (model, sha):
            if sha != cfg["models"][arm]:
                raise ValueError("Different GGUF")
            tmp = file(arm).with_suffix(".partial")
            subprocess.run(
                [EXE, model, ids.trace.DATA, tmp], input=prompts, text=True, check=True
            )
            if tmp.stat().st_size != COUNT * 4 * ROWS:
                raise ValueError("Incomplete dump")
            tmp.replace(file(arm))
    with file(BASE).open("rb") as original, file(GUIDED).open("rb") as change:
        for _ in range(ROWS):
            if original.read(r.WIDTH * 4) != change.read(r.WIDTH * 4):
                raise ValueError("Edit changed upstream activations")
            for f in (original, change):
                f.seek((COUNT - r.WIDTH) * 4, 1)
    data = {"program": checksum(EXE), "records": {k: checksum(file(k)) for k in ARMS}}
    b.ref.STORE.save(DONE, cfg, data, checked)
    return checked()


def jobs():
    from campaign import Work

    yield Work(
        "reasoning-swap-inputs",
        ids.DONE,
        ("bash", "run-reasoning-swap-inputs"),
        (ids.trace.DONE,),
    )
    deps = tuple(runtime.marker(a, p) for a in ARMS for p in runtime.test.PANELS)
    yield Work(
        "reasoning-swap-input-effects",
        DONE,
        ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name),
        (ids.DONE, *deps),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
        print("Verified upstream equality and rollback", ROWS, len(ARMS), flush=True)
