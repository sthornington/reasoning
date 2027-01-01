"""Export the new masks at exactly the original Joint layer widths and file budgets."""

from pathlib import Path
from types import SimpleNamespace

import dense_scale_carry as study
from binding_portable import checksum
from width_study import read

previous = study.previous
j, c, d, f = study.j, study.c, study.d, study.f
ROOT = study.ROOT / "deploy"
READY = ROOT / "files.json"
SCRIPT = Path(__file__)
ARMS = study.ARMS


def config():
    return {
        "driver": checksum(SCRIPT),
        "writer": checksum(previous.SCRIPT),
        "base": checksum(d.SCRIPT),
        "packing": checksum(previous.previous.SCRIPT),
        "selection": read(study.READY)["digest"],
        "control": read(previous.READY)["digest"],
        "source": d.original("padded")[1],
    }


def masks():
    fixed = study.checked()["keep"]
    return [{"keep": {m: fixed[m][k] for m in ARMS}} for k in f.LAYERS]


def writer(m):
    _, n = study.LAYOUT[m]
    item = previous.writer("joint" + str(n))
    item.files = lambda _: files(m)
    return item


builder = j.d.previous.isolate(previous.previous)
builder.ROOT, builder.READY, builder.ARMS = ROOT, READY, ARMS
builder.study = SimpleNamespace(
    checked=masks, LAYOUT=study.LAYOUT, CUTS=study.CUTS, READY=study.READY
)
builder.config, builder.writer = config, writer
files = builder.files


def checked(file=READY, verify=False):
    data = builder.checked(file, verify)
    parent = previous.checked()["refs"]
    for m, item in data["refs"].items():
        ref = parent["joint" + str(study.LAYOUT[m][1])]
        if ref["model"] == item["model"] or any(
            item[k] != ref[k] for k in ("bytes", "parameters")
        ):
            raise ValueError("Unmatched deployed control")
    return data


def deployment(m):
    if m in (c.BASE, c.RESET, *study.REFS):
        return previous.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def jobs():
    from campaign import Work

    yield from study.jobs()
    yield Work(
        "carry-pack",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--carry-pack"),
        (study.READY, study.TEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        builder.run()
        checked(verify=True)
