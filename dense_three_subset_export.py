"""Build compact frozen models and verify width, bytes, and the full restoration."""

from contextlib import contextmanager
from functools import cache
from pathlib import Path

import dense_three_subset as plan
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
pack, prior, reader = plan.pack, plan.prior, plan.reader
BASE, RESET, ORDER = plan.BASE, plan.RESET, plan.ORDER
ROOT = plan.ROOT / "physical"
READY = ROOT / "manifest.json"
stream = reader.cap.z.h.s.w.fit.cap.physical.stream
verify = prior.local.cut.depth.tr.r.t.a.verify


def head(a):
    if a not in ORDER:
        raise ValueError("Unknown subset")
    return reader.head(reader.C, reader.LINK)


def config():
    return {
        "program": checksum(SCRIPT),
        "pack": checksum(pack.SCRIPT),
        "selection": read(plan.READY)["digest"],
        "prior": read(prior.READY)["digest"],
        "head": checksum(head(BASE)),
    }


def reference():
    return prior.checked()["files"][reader.C]


def sizes(base, removed):
    n = len(removed)
    adapted = sum(i in plan.fit.plan.old.ADAPTED for i, _ in removed)
    # Gate and up rows plus matching down columns. Each Q3_K group takes
    # 110 bytes per residual channel. Adapter A uses four fp16 rows.
    return (
        base["parameters"] - 256 * (3 * pack.W * n + 4 * adapted),
        base["bytes"] - 330 * pack.W * n - 2048 * adapted,
    )


def build(a, paths):
    if a not in ORDER:
        raise ValueError("Wrong deployment")
    kept = plan.layout()
    ids = [] if a in (BASE, RESET) else plan.checked()[a]["removed"]
    groups = plan.remaining(kept, ids)
    parent = pack.rank.fit.parent()
    orig = pack.rank.fit.checked()["files"][pack.rank.fit.BASE]
    verify(orig, parent)
    model, adapter = [
        pack.export(s, bool(i), groups, d)
        for i, (s, d) in enumerate(zip(parent, paths, strict=True))
    ]
    verify(orig, parent)
    record = {
        "model": model[0],
        "adapter": adapter[0],
        "bytes": model[1] + adapter[1],
        "parameters": model[2] + adapter[2],
    }
    verify(record, paths)
    if (record["parameters"], record["bytes"]) != sizes(reference(), ids) or (
        not ids and record != reference()
    ):
        raise ValueError("Changed costs or reference")
    return record


def validate(doc, base, plans):
    if set(doc) != set(ORDER[:-1]) or doc[BASE] != base:
        raise ValueError("Incomplete file set")
    for a in plan.EDITS:
        r = doc[a]
        if (r["parameters"], r["bytes"]) != sizes(base, plans[a]["removed"]):
            raise ValueError("Wrong deployment cost")
    if len({r["model"] for r in doc.values()}) != len(doc):
        raise ValueError("Indistinguishable models")
    for n in plan.BUDGETS:
        if len({doc[m + str(n)]["bytes"] for m in plan.METHODS}) != 1:
            raise ValueError("Unmatched files")
    return {"files": doc}


@cache
def checked(file=READY):
    doc = plan.STORE.load(file, config())
    return validate(doc["files"], reference(), plan.checked())


@contextmanager
def opened(a):
    expected = checked()["files"][BASE if a == RESET else a]
    with prior.folder() as paths:
        if build(a, paths) != expected:
            raise ValueError("Reconstruction failed")
        yield paths
        verify(expected, paths)


@cache
def engine():
    import sys

    z = isolated(stream)
    z.SCRIPT, z.ROOT, z.fit = SCRIPT, ROOT, sys.modules[__name__]
    return z


def run():
    if READY.is_file():
        return checked()
    reader.checked()
    cfg = config()
    plans = plan.checked()
    if plans != plan.compute():
        raise ValueError("Unstable selection")
    doc = {}
    for a in ORDER:
        with prior.folder() as paths:
            record = build(a, paths)
            if a != RESET:
                doc[a] = record
            elif record != doc[BASE]:
                raise ValueError("Failed rollback")
            print(
                a,
                record["parameters"],
                record["bytes"] + head(a).stat().st_size,
                flush=True,
            )
    if cfg != config():
        raise ValueError("Changed inputs")
    ROOT.mkdir(parents=True, exist_ok=True)
    plan.STORE.save(READY, cfg, validate(doc, reference(), plans), checked)


def job():
    from campaign import Work

    return Work(
        "subset-export",
        READY,
        ("flock", ".local/subsets.lock", "python3", "-B", SCRIPT.name),
        (plan.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
