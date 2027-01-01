"""Test necessity and sufficiency of the repeated block-zero cut on other scenarios."""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_stop_probe as stop
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit, mask = stop.fit, stop.mask
prior = stop.pilot.prior
data = prior.data
ROOT = fit.ROOT / "first"
EXE, BUILD = ROOT / "first", ROOT / "native.json"
BASE, FIRST, RESET = "original", "first", "restore"
BUDGETS = (53, 26, 106)
ORDER = (BASE, FIRST, *(a + str(n) for n in BUDGETS for a in ("full", "later")), RESET)
READY = ROOT / (RESET + ".json")


def selection():
    index = data.pairs(data.questions())
    # For scenario one query the left input with right held high. Swap roles
    # and hold the left input low on scenario two. Include both goals.
    ids = tuple(
        i
        for (_, n, x, y, q, _, c), i in sorted(index.items())
        if c == "word"
        and ((n == 1 and q == 0 and y == 1) or (n == 2 and q == 1 and x == 0))
    )
    if len(ids) != 32 or set(ids) & set(prior.selection()):
        raise ValueError("Pilot overlap")
    return ids


@cache
def inputs():
    records = prior.trials.crossed.requests(prior.trials.CROSS)
    seq = [records[i] for i in selection()]
    if any(x[:2] != [0, 0] for x in seq):
        raise ValueError("External comparison")
    return seq


def plans(selections):
    chosen = {n: selections["paired" + str(n)] for n in BUDGETS}
    first = [p for p in chosen[26] if p[0] == 0]
    if len(first) != 11 or any(
        [p for p in arr if p[0] == 0] != first for arr in chosen.values()
    ):
        raise ValueError("Different block zero groups")
    result = {BASE: [], FIRST: first}
    for n, groups in chosen.items():
        result["full" + str(n)] = groups
        result["later" + str(n)] = [p for p in groups if p[0]]
    return result


def program():
    code = mask.program(mask.LOGIC)
    if code.count("constexpr bool gpu=true;") != 1:
        raise ValueError("Changed masking engine")
    return code.replace("constexpr bool gpu=true;", "constexpr bool gpu=false;")


@cache
def native():
    z = isolated(mask.prior.base.fresh.logic.native)
    z.ROOT, z.EXE, z.BUILD, z.SCRIPT, z.program = ROOT, EXE, BUILD, SCRIPT, program
    check = z.built
    z.built = lambda file=BUILD: check(file)
    return z


def head(a):
    if a not in ORDER:
        raise ValueError("Unknown intervention")
    return ROOT / ((BASE if a == RESET else a) + ".head")


def headers():
    ref = fit.head(fit.BASE).read_bytes()
    return {
        k: ref + mask.flags(ids) for k, ids in plans(fit.checked()["selected"]).items()
    }


def config(a):
    if head(a).read_bytes() != headers()[BASE if a == RESET else a]:
        raise ValueError("Mask changed")
    return {
        "driver": checksum(SCRIPT),
        "decoder": checksum(mask.SCRIPT),
        "native": native().built(),
        "sessions": checksum(prior.SCRIPT),
        "head": checksum(head(a)),
        "inputs": digest(inputs()),
        "source": read(fit.READY)["digest"],
        "arm": a,
    }


@cache
def stage():
    z = isolated(prior)
    z.ROOT, z.SCRIPT, z.config, z.inputs = ROOT, SCRIPT, config, inputs
    z.runner = SimpleNamespace(CPU="cpu", native=lambda k: native())
    z.fit = SimpleNamespace(
        BASE=BASE,
        RESET=RESET,
        ORDER=ORDER,
        EDITS=(),
        head=head,
        parent=fit.parent.parent,
        local=fit.local,
    )
    return z


def run():
    native().build()
    native().built()
    for a, raw in headers().items():
        if head(a).exists() and head(a).read_bytes() != raw:
            raise ValueError("Conflicting masks")
        if not head(a).exists():
            head(a).write_bytes(raw)
    ref = fit.checked()["files"][fit.BASE]
    with fit.opened(fit.BASE):
        for a in ORDER:
            replies, h, sec, _rss = stage().run_one(a, dict.fromkeys(ORDER, ref))
            print(
                "Verified",
                a,
                len(h),
                sum(t[0] == 2 for t, s in replies),
                round(sec, 2),
                flush=True,
            )


def job():
    from campaign import Work

    return Work(
        "early-first-isolate",
        READY,
        ("flock", ".local/first-isolate.lock", "python3", "-B", SCRIPT.name),
        (fit.READY, mask.READY, stop.pilot.stage().marker("paired53")),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
