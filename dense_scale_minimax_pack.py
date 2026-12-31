"""Write variable-width packed cuts with the same group counts and adapter cost."""

from pathlib import Path
from types import SimpleNamespace

import dense_scale_memory_pack as previous
import dense_scale_minimax as study
from binding_portable import checksum
from width_study import read

j, c, d, f = study.j, study.c, study.d, study.f
SCRIPT = Path(__file__)
ROOT = study.ROOT / "deploy"
READY = ROOT / "files.json"
ARMS = study.ARMS


def config():
    return {
        "builder": checksum(SCRIPT),
        "packing": checksum(previous.SCRIPT),
        "writer": checksum(d.SCRIPT),
        "selection": read(study.READY)["digest"],
        "fixed": read(previous.READY)["digest"],
        "ranking": read(study.prior.READY)["digest"],
        "source": d.original("padded")[1],
    }


def masks():
    counts = study.checked()["plan"]
    fixed = study.prior.checked()
    selections = []
    for k in f.LAYERS:
        ids = study.order(fixed[k])
        selections.append({"keep": {m: sorted(ids[counts[m][k] :]) for m in ARMS}})
    return selections


def widths(counts, n):
    if (
        len(counts) != len(f.LAYERS)
        or any(type(v) != int or abs(v - n) > study.RADIUS for v in counts)
        or any(
            sum(counts[k] for k in group) != n * len(group) for group in study.CLASSES
        )
    ):
        raise ValueError("Unexpected slice or adapter cost")
    return [
        (f.GROUPS - (counts[k] if k in f.LAYERS else 0)) * f.BLOCK for k in range(26)
    ]


def writer(m):
    _, n = study.LAYOUT[m]
    pack = d.j.d.previous.isolate(d)
    pack.WIDTHS = widths(study.checked()["plan"][m], n)
    pack.ADAPTER_DROP = previous.budget(n)[0] - len(f.LAYERS) * n * f.W * 3 * f.BLOCK
    pack.files = lambda _: files(m)
    # The original byte audit uses one shared width. Give it this layer's
    # actual width in a private copy, leaving other exports unchanged.
    pack.f = j.d.previous.isolate(f)
    original = pack.audit

    def audit(old, new, rows, mode):
        k = pack.site(old.name)
        if mode != "cut":
            raise ValueError("Only unchanged scales are allowed")
        if k in f.LAYERS:
            pack.f.KEEP = pack.WIDTHS[k] // f.BLOCK
            if len(rows[k]["keep"]) != pack.f.KEEP:
                raise ValueError("Mask disagrees with layer width")
        return original(old, new, rows, mode)

    pack.audit = audit
    return pack


builder = j.d.previous.isolate(previous)
builder.ROOT, builder.READY, builder.ARMS = ROOT, READY, ARMS
builder.study = SimpleNamespace(
    checked=masks, LAYOUT=study.LAYOUT, CUTS=study.CUTS, READY=study.READY
)
builder.config, builder.writer = config, writer
files = builder.files


def checked(file=READY, verify=False):
    doc = builder.checked(file, verify)
    refs = previous.checked()["refs"]
    for m, item in doc["refs"].items():
        reference = refs["residual" + str(study.LAYOUT[m][1])]
        if (
            any(item[k] != reference[k] for k in ("parameters", "bytes"))
            or item["model"] == reference["model"]
        ):
            raise ValueError("Missed fixed-budget or selection control")
    return doc


def deployment(m):
    if m in (c.BASE, c.RESET):
        return d.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def prepare():
    from campaign import Work

    cpu = ("flock", ".local/budget-gram.lock", "./run-block-cut", "--minimax")
    yield Work(
        "minimax-fit",
        study.READY,
        (*cpu, "fit"),
        (study.prior.READY, study.z.marker(study.z.FIT)),
    )
    yield Work(
        "minimax-held",
        study.TEST,
        (*cpu, "held"),
        (study.READY, study.z.marker(study.z.HELD), study.prior.TEST),
    )
    yield Work(
        "minimax-pack",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--minimax-pack"),
        (study.READY, previous.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        builder.run()
        checked(verify=True)
