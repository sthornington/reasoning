"""Keep block zero and pay the same number of bytes in later blocks."""

from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import dense_three_first_block as first
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit, prior, data = first.fit, first.prior, first.data
BASE, RESET = fit.BASE, fit.RESET
ROOT = fit.ROOT / "reallocated"
READY = ROOT / "restore.json"
BUDGETS = (26, 53)
TYPES = ("spared", "paired", "shuffled", "random")
EDITS = {k + str(n): (k, n) for n in BUDGETS for k in TYPES}
ORDER = (BASE, *EDITS, RESET)
ADAPTED = (2, 3, 5, 7, 8, 10, 12)


def selection():
    index = data.pairs(data.questions())
    ids = tuple(
        i
        for (_, n, x, y, q, _, _), i in sorted(index.items())
        if (n == 3 and q == 0 and y == 0) or (n == 4 and q == 1 and x == 1)
    )
    if len(set(ids)) != 96 or set(ids) & set(first.selection() + prior.selection()):
        raise ValueError("Overlapping pilot")
    return ids


@cache
def inputs():
    items = prior.trials.crossed.requests(prior.trials.CROSS)
    seq = [items[i] for i in selection()]
    if any(x[:2] != [0, 0] for x in seq):
        raise ValueError("External comparison")
    return seq


def plans(old):
    first.plans(old)
    trace = old["paired106"]
    other = old["random106"]
    if len(trace) != 106 or [i for i, _ in trace] != [i for i, _ in other]:
        raise ValueError("Mismatched layer order")
    groups = {}
    for n in BUDGETS:
        # Omit block zero. Only replace with another layer that has an adapter,
        # preserving the exact parameter and byte count in both files.
        idx = [j for j, (i, _) in enumerate(trace[:n]) if i]
        idx.extend(
            [j for j, (i, _) in enumerate(trace) if j >= n and i in ADAPTED][:11]
        )
        if len(idx) != n:
            raise ValueError("Insufficient later groups")
        for name, key, seq in (
            ("spared", "paired", trace),
            ("shuffled", "random", other),
        ):
            moved = [seq[j] for j in idx]
            if (
                seq[:n] != old[key + str(n)]
                or len(set(map(tuple, moved))) != n
                or any(i == 0 for i, _ in moved)
                or sum(i in ADAPTED for i, _ in moved)
                != sum(i in (0, *ADAPTED) for i, _ in seq[:n])
            ):
                raise ValueError("Unmatched reallocation")
            fit.pack.layout(moved)
            groups[name + str(n)] = moved
            groups[key + str(n)] = seq[:n]
    return groups


@cache
def stage():
    z = isolated(prior)
    z.ROOT, z.SCRIPT, z.inputs = ROOT, SCRIPT, inputs
    z.fit = SimpleNamespace(
        SCRIPT=fit.SCRIPT,
        READY=fit.READY,
        local=fit.local,
        BASE=BASE,
        RESET=RESET,
        ORDER=ORDER,
        EDITS=EDITS,
        head=lambda a: fit.head(BASE),
        parent=fit.parent.parent,
    )
    cfg = z.config
    z.config = lambda a: {
        **cfg(a),
        "reader": checksum(prior.SCRIPT),
        "writer": checksum(fit.pack.SCRIPT),
        "isolation": read(first.READY)["digest"],
        "groups": digest(plans(fit.checked()["selected"]).get(a, [])),
    }
    return z


def refs(a, doc, files):
    if a not in EDITS:
        fit.verify(BASE, files, doc["files"][BASE])
        return {BASE: doc["files"][BASE]}
    name, n = EDITS[a]
    ids = plans(doc["selected"])[a]
    ref = fit.pack.build(ids, files)
    fit.validate(ref, doc["files"][BASE], ids)
    old = doc["files"]["paired" + str(n)]
    if any(ref[k] != old[k] for k in ("parameters", "bytes")) or (
        name in ("paired", "random") and ref != doc["files"][a]
    ):
        raise ValueError("Mismatched physical comparison")
    fit.verify(BASE, files, ref)
    return {a: ref}


def run():
    first.stage().results(first.RESET)
    ROOT.mkdir(exist_ok=True, parents=True)
    doc = fit.checked()
    z = stage()
    for a in ORDER:
        if not z.marker(a).exists():
            with TemporaryDirectory(dir="/dev/shm", prefix="reason-relocate-") as tmp:
                files = fit.parent.parent()
                if a in EDITS:
                    files = tuple(Path(tmp) / k for k in ("base.gguf", "adapter.gguf"))
                    z.fit.MODEL = files[0]
                    z.fit.side = lambda key, adapter=files[1]: adapter
                known = refs(a, doc, files)
                z.run_one(a, known)
                fit.verify(BASE, files, known[BASE if a == RESET else a])
        raw, signal, sec, rss = z.results(a)
        print(
            "Verified matched export",
            a,
            len(raw),
            len(signal),
            round(sec, 2),
            round(rss, 1),
            flush=True,
        )
    if fit.checked() != doc:
        raise ValueError("Source changed")


def job():
    from campaign import Work

    return Work(
        "early-reallocation",
        READY,
        ("flock", ".local/reallocated.lock", "python3", "-B", SCRIPT.name),
        (fit.READY, first.READY, first.stop.pilot.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
