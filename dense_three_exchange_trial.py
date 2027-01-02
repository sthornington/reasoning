"""Check reloaded FFN edits on decisions, independent sessions and unaided tasks."""

import sys
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_group_exchange as screen
from dense_action_parent import isolated
from memory_watch import prepare_student

m = screen.frozen
C = m.SMALL
SCRIPT = Path(__file__)
ROOT = screen.ROOT / "generation"
TASK = m.NEW
TOOL = "tools"
LOGIC = m.old.sessions.test.PANELS
BASE, BEST, MATCH, ADVERSE, RESET = ORDER = screen.ARMS
WRITES = screen.HEADS
FROZEN = WRITES[0]


@cache
def physical(arm):
    if arm not in ORDER:
        raise ValueError("Unknown edit")
    site = isolated(m.old.trial.trial.physical)

    def documents():
        return {"files": {C: screen.checked()[arm][1]}}

    @contextmanager
    def opened(c):
        if c != C:
            raise ValueError("Unknown reduced model")
        sel, ref, _ = screen.checked()[arm]
        with screen.s.export.folder() as files:
            if screen.physical(sel, files) != ref:
                raise ValueError("Regenerated edit changed")
            yield files
            screen.s.export.local.cut.depth.tr.r.t.a.verify(ref, files)

    site.SCRIPT = SCRIPT
    site.export = SimpleNamespace(
        SCRIPT=SCRIPT,
        READY=screen.READY,
        pack=screen.pack,
        ORDER=(C,),
        BASE=C,
        RESET="unused",
        head=lambda c: m.head(c, FROZEN),
        checked=documents,
        opened=opened,
    )
    return site


@cache
def suite(arm):
    pt = physical(arm)
    local = isolated(m)
    trial = local.study(TASK)
    trial.SCRIPT = trial.trial.SCRIPT = SCRIPT
    trial.trial.physical = pt
    trial.trial.ROOT = ROOT / arm / "price"
    support = isolated(m.old).sessions
    support.engine.physical = support.test.physical = pt
    support.test.ROOT = ROOT / arm / "controls"
    support.engine.ROOT = ROOT / arm / "tools"
    support.engine.SCRIPT = support.test.SCRIPT = SCRIPT
    fit = SimpleNamespace(**vars(m.model))
    fit.cap = m.old.model.cap
    support.engine.fit = support.test.fit = fit
    support.engine.ORDER = fit.ORDER = (FROZEN,)
    return trial, support


def stage(arm, p):
    trial, support = suite(arm)
    if p == TASK:
        return trial.stage(C)
    if p == TOOL:
        return support.engine.stage(C)
    if p in LOGIC:
        return support.test.stage(C, p)
    raise ValueError("Unknown test")


def identity(arm, p, a):
    if arm not in ORDER or a not in (WRITES if p == TASK else (FROZEN,)):
        raise ValueError("Unknown test")
    return (a,) if p == TOOL else (p, a)


def marker(arm, p, a=FROZEN):
    return stage(arm, p).marker(*identity(arm, p, a))


def checked(arm, p, a=FROZEN):
    z = stage(arm, p)
    args = identity(arm, p, a)
    ref = screen.checked()[arm][1]
    cfg = z.config(*args)
    actual = cfg["model"] if p == TOOL else cfg["original"]["model"]
    if actual != ref or cfg["head"] != screen.checksum(m.head(C, a)):
        raise ValueError("Weight or module mismatch")
    output = z.checked(*args)
    if p == TASK:
        if len(output[0]) != m.fresh.N or output[1] != z.checked(p, FROZEN)[1]:
            raise ValueError("Decision head changed earlier signals")
        if arm in (BASE, RESET) and m.study(p).stage(C).checked(p, a)[:2] != output[:2]:
            raise ValueError("Repeated frozen source changed")
    if arm == RESET:
        first = stage(BASE, p).checked(*args)
        if p == TOOL:
            if not m.old.sessions.unchanged(first, output) or first[0] != output[0]:
                raise ValueError("Session rollback failed")
        elif first[:2] != output[:2]:
            raise ValueError("Restored replies or upstream traces changed")
    return output


def run(arm, p, a):
    args = identity(arm, p, a)
    m.checked(C)
    z = stage(arm, p)
    if p == TOOL:
        suite(arm)[1].worker.guard(z)
    marker(arm, p, a).parent.mkdir(parents=True, exist_ok=True)
    with physical(arm).engine().active(C):
        prepare_student([SCRIPT.name])
        z.run(*args)
        checked(arm, p, a)
    print("Verified physical group edit", arm, p, a, flush=True)


def jobs(p, a=FROZEN):
    from campaign import Work

    driver = next(m.jobs(TASK, C)).command[:-4]
    native = m.old.fit
    deps = [
        screen.READY,
        native.native(native.TOOLS if p == TOOL else native.LOGIC).BUILD,
        native.marker(m.SOURCE),
    ]
    if p == TASK:
        deps.extend([m.fresh.READY, m.study(p).stage(C).marker(p, a)])
    for arm in ORDER:
        dest = marker(arm, p, a)
        prior = (marker(arm, TASK),) if p == TASK and a != FROZEN else ()
        yield Work(
            "ffn-exchange-" + p + "-" + a + "-" + arm,
            dest,
            (*driver, SCRIPT.name, arm, p, a),
            (*deps, *prior),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
