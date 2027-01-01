"""Compare first-decision interventions with real gain and depth edits."""

import math
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_budget_guard as guard
import dense_three_span_runner as runner
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
cut = runner.cut
first = cut.parent
control = guard.base.control
budget = guard.budget
ROOT = cut.ROOT / "eval"
FLOOR, OPPOSITE = "strengthen", "opposite"
PATCH = (FLOOR, OPPOSITE)
LIMIT = 1 / 16
PILOT, STOCK, LOGIC = "pilot", "stock", "logic"
PANELS = (PILOT, STOCK, LOGIC)
ARMS = {
    PILOT: (cut.FULL, cut.FAR, cut.CUT, cut.CUT_FAR, cut.NEAR, *PATCH, cut.RESET),
    STOCK: (cut.FULL, cut.FAR, cut.NEAR, cut.RESET),
    LOGIC: (cut.FULL, cut.FAR, cut.CUT, cut.CUT_FAR, cut.RESET),
}


def subset(qs):
    """Preserve name swaps and both thresholds. Rotate direction and code by group."""
    codes = ("word", "ab", "ba")
    return [
        i
        for i, q in enumerate(qs)
        if q.direction == (q.world + q.left + q.right) % 2
        and q.code == codes[(q.world + 2 * q.left + q.right) % 3]
    ]


def intervention(arm, value):
    if arm not in PATCH or not math.isfinite(value):
        raise ValueError("Unregistered intervention")
    if abs(value) >= LIMIT or value == 0:
        return value
    return math.copysign(LIMIT, value) * (1 if arm == FLOOR else -1)


def source(panel):
    if panel == PILOT:
        return first.marker(cut.FULL)
    if panel == STOCK:
        return budget.marker(panel, cut.FULL)
    if panel == LOGIC:
        return guard.marker(cut.FULL)
    raise ValueError("Unknown readout panel")


@cache
def sample(panel):
    if panel == LOGIC:
        qs = guard.logic.panel.stage().questions()
        ids = guard.logic.inputs()
    else:
        cases = (
            first.data.trial.stage(first.PANEL).cases
            if panel == PILOT
            else budget.fit.teacher.stock
        )
        qs = cases.questions()
        ids = cases.checked()
    idx = subset(qs) if panel == PILOT else list(range(len(qs)))
    if len(ids) != len(qs) or len(idx) != {PILOT: 384, STOCK: 2304, LOGIC: 1152}[panel]:
        raise ValueError("Wrong input count")
    return idx, [qs[i] for i in idx], [ids[i] for i in idx]


@cache
def baseline(panel):
    if panel == PILOT:
        a, h = first.actual(cut.FULL)[:2]
    elif panel == STOCK:
        a, h = budget.stage(panel).checked(panel, cut.FULL)[:2]
    elif panel == LOGIC:
        a, h = guard.stage().checked(guard.PANEL, cut.FULL)[:2]
    else:
        raise ValueError("Unknown reference")
    ids = sample(panel)[0]
    return [a[i] for i in ids], [h[i] for i in ids]


@cache
def requests(panel, arm):
    seq = sample(panel)[2]
    if arm not in PATCH:
        return [[0, 0, *s] for s in seq]
    logic = control.logic

    def pair(x):
        target = intervention(arm, x)
        if target == x:
            return [0, 0]
        return [1, logic.WORD.unpack(logic.FLOAT.pack(target))[0]]

    return [[*pair(x), *s] for x, s in zip(baseline(panel)[1], seq, strict=True)]


def original(arm):
    return cut.FULL if arm in PATCH else arm


@cache
def stage(panel):
    s = isolated(control)
    s.ROOT, s.CROSS, s.ARMS = ROOT, panel, ARMS
    s.gain = SimpleNamespace(**vars(control.gain))
    s.gain.BASE = cut.FULL
    s.gain.adapter = original
    s.gain.head = lambda arm: cut.head(original(arm))
    s.fit = cut
    s.runner = SimpleNamespace(EXE=control.runner.EXE)
    old_buffers = s.buffers

    def buffers(p, arm):
        if arm in cut.SHORT:
            return runner.memory(
                s.marker(p, arm).with_suffix(".log").read_text(errors="replace")
            )
        return old_buffers(p, arm)

    s.buffers = buffers

    def cfg(p, arm):
        if p != panel or arm not in ARMS[p]:
            raise ValueError("Wrong intervention")
        info = cut.checked()
        model = original(arm)
        native = runner if arm in cut.SHORT else control.runner
        expected = info["heads"].get(
            cut.FAR if model == cut.CUT_FAR else model, cut.config()["gain"]
        )
        return {
            "driver": checksum(SCRIPT),
            "origin": checksum(control.SCRIPT),
            "arm": arm,
            "panel": p,
            "head": expected,
            "original": {"model": cut.deployment(model)[1]},
            "native": native.instrument().built(),
            "request": digest(requests(p, arm)),
            "reference": read(source(p))["digest"],
            "files": read(cut.READY)["digest"],
        }

    s.config = cfg

    @cache
    def check(p, arm, file=None):
        # Each arm has its own request and native executable. A private module
        # keeps nested reference checks from changing either choice.
        proxy = isolated(control)
        proxy.ROOT, proxy.ARMS, proxy.CROSS = s.ROOT, s.ARMS, s.CROSS
        proxy.config, proxy.buffers = cfg, buffers
        proxy.requests = lambda k: requests(k, arm)
        # Check the restoration explicitly against the parent trial below.
        proxy.gain = SimpleNamespace(
            LOUD=None, RESCALE=None, RESET=None, BASE=cut.FULL, CENTER=None
        )
        result = proxy.checked(p, arm, file)
        old, ref = baseline(p)
        records, h = result[:2]
        if h != ref:
            raise ValueError("Changed upstream decision")
        if arm in (cut.FULL, cut.RESET) and records != old:
            raise ValueError("Original reply drifted")
        if arm in PATCH and any(
            a != b and intervention(arm, x) == x
            for a, b, x in zip(old, records, h, strict=True)
        ):
            raise ValueError("Untreated response changed")
        return result

    s.checked = check
    run = s.run

    def generate(p, arm):
        s.runner.EXE = runner.EXE if arm in cut.SHORT else control.runner.EXE
        s.requests = lambda k: requests(k, arm)
        run(p, arm)

    s.generate = generate
    return s


def marker(panel, arm):
    return stage(panel).marker(panel, arm)


def jobs(panel):
    from campaign import Work

    deps = [cut.READY, runner.BUILD, control.runner.BUILD, source(panel)]
    if panel == PILOT:
        deps.append(first.marker(cut.RESET))
    elif panel == STOCK:
        deps.extend((marker(PILOT, cut.RESET), budget.marker(panel, cut.RESET)))
    else:
        deps.extend((marker(PILOT, cut.RESET), guard.marker(guard.fit.RESET)))
    for arm in ARMS[panel]:
        dest = marker(panel, arm)
        yield Work(
            "delivery-" + panel + "-" + arm,
            dest,
            (*cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        p, a = sys.argv[1:]
        stage(p).generate(p, a)
