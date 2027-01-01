"""Causal first-token comparisons on the byte-matched CPU pilots, never for deployment."""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_mode_cause as exchange
import dense_three_prompt_trial as tested
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit = tested.fit
move = tested.plan.old
prior = move.prior
ROOT = fit.ROOT / "swap"
EXE, BUILD = ROOT / "swap", ROOT / "native.json"
BASE, RESET = "original", "restore"
CUTS = ("spared26", "spared53")
ARMS = {BASE: (BASE, None)}
for cut in CUTS:
    ARMS["self-" + cut] = (cut, cut)
    ARMS["supply-" + cut] = (cut, BASE)
    ARMS["reverse-" + cut] = (BASE, cut)
    ARMS["opposite-" + cut] = (cut, BASE)
ARMS[RESET] = (BASE, None)
ORDER = tuple(ARMS)
READY = ROOT / "restore.json"


def program():
    src = prior.runner.program(prior.runner.CPU)
    check = 'check(!b.patch,"External signal forbidden");'
    if src.count(check) != 1 or "bridge.patch=use && step==0;" not in src:
        raise ValueError("Unexpected diagnostic site")
    return src.replace(check, "if(b.patch) b.value=b.forced;")


@cache
def native():
    z = isolated(prior.runner.prior.base.fresh.logic.native)
    z.ROOT, z.EXE, z.BUILD, z.SCRIPT, z.program = ROOT, EXE, BUILD, SCRIPT, program
    built = z.built
    z.built = lambda file=BUILD: built(file)
    return z


def opposite(qs):
    index = {(q.group, q.code, q.direction, q.side): i for i, q in enumerate(qs)}
    result = [index[q.group, q.code, q.direction, 1 - q.side] for q in qs]
    if len(index) != len(qs) or any(
        j == i or result[j] != i or qs[i].answer == qs[j].answer
        for i, j in enumerate(result)
    ):
        raise ValueError("Changed paired donor")
    return result


@cache
def inputs(a):
    _, donor = ARMS[a]
    seq = move.inputs()
    if donor is None:
        return seq
    signal = move.stage().results(donor)[1]
    if a.startswith("opposite-"):
        qs = move.data.questions()
        signal = [signal[j] for j in opposite([qs[i] for i in move.selection()])]
    return exchange.force([x[2:] for x in seq], signal)


def config(a):
    target, source = ARMS[a]
    return {
        "driver": checksum(SCRIPT),
        "native": native().built(),
        "dependencies": [
            checksum(s.SCRIPT)
            for s in (exchange, move, prior, prior.runner, tested, fit.pack)
        ],
        "restore": read(move.READY)["digest"],
        "files": read(fit.READY)["digest"],
        "head": checksum(fit.head(target)),
        "inputs": digest(inputs(a)),
        "arm": a,
        "before": [
            read(move.stage().marker(x))["digest"]
            for x in (target, source)
            if x is not None
        ],
    }


@cache
def stage(a):
    z = isolated(prior)
    z.ROOT, z.SCRIPT, z.config = ROOT, SCRIPT, config
    z.inputs = lambda: inputs(a)
    z.fit = SimpleNamespace(
        local=fit.local,
        BASE=BASE,
        RESET=RESET,
        ORDER=ORDER,
        EDITS=ORDER,
        head=lambda arm: fit.head(ARMS[arm][0]),
    )
    z.runner = SimpleNamespace(CPU="cpu", native=lambda k: native())
    return z


def checked(a):
    raw = stage(a).results(a)
    old = move.stage().results(ARMS[a][0])
    if raw[1] != old[1] or (
        (a in (BASE, RESET) or a.startswith("self-")) and raw[0] != old[0]
    ):
        raise ValueError("Changed upstream comparison or sham control")
    return raw


def run():
    move.stage().results(move.RESET)
    native().build()
    doc = fit.checked()
    prior_plans = move.plans(move.fit.checked()["selected"])
    if any(doc["selected"][cut] != prior_plans[cut] for cut in CUTS):
        raise ValueError("Different recipients")
    for a, (target, _) in ARMS.items():
        z = stage(a)
        if not z.marker(a).exists():
            with fit.opened(target) as paths:
                z.fit.MODEL = paths[0]
                z.fit.side = lambda arm, p=paths[1]: p
                z.run_one(a, {BASE if a == RESET else a: doc["files"][target]})
        result = checked(a)
        print("Verified matched diagnostic", a, len(result[0]), flush=True)


def job():
    from campaign import Work

    return Work(
        "prompt-swap",
        READY,
        ("flock", ".local/prompt-swap.lock", "python3", "-B", SCRIPT.name),
        (fit.READY, move.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
