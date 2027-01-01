"""A causal test of continued delivery after the student's first generated token."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_mux_trial as prior
import dense_three_tail_states as states
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = states.ROOT / "delivery"
BUILD, EXE = ROOT / "runner.json", ROOT / "mute"
base, native, fit = prior.control, prior.control.runner, prior.fit
mux = fit.mux
PANEL = prior.CROSS
OPEN, RESTORE = "open", "restore"
MUTED = (fit.BASE, mux.ROUTE, mux.SWAP, mux.WIDE, mux.OTHER)
ORDER = OPEN, *MUTED, RESTORE


def program():
    code = native.program()
    before = "bridge.patch=use && step==0;"
    if code.count(before) != 1 or code.count("if(b.patch) b.value=b.forced;") != 1:
        raise ValueError("Changed delivery path")
    return code.replace(
        before, 'check(!use && bits==0,"Only natural inputs"); bridge.patch=step>0;'
    )


@cache
def runner():
    z = isolated(native)
    z.ROOT, z.BUILD, z.EXE, z.SCRIPT = ROOT, BUILD, EXE, SCRIPT
    z.program = program
    return z


def model(name):
    if name not in ORDER:
        raise ValueError("Unknown continuation arm")
    return mux.ROUTE if name in (OPEN, RESTORE) else name


def spec(name):
    src = model(name)
    return {
        **prior.stage().spec(src),
        "test": name,
        "continuation": checksum(SCRIPT),
        "unmodified": read(prior.stage().marker(PANEL, src))["digest"],
    }


def validate(name, result, original):
    replies, signals = result[:2]
    old, ref = original[:2]
    if signals != ref or (name not in MUTED and old != replies):
        raise ValueError("Upstream signal changed or failed restoration")
    for (ids, _), (before, _) in zip(replies, old, strict=True):
        if ids[0] != before[0]:
            raise ValueError("Changed initial decision")


@cache
def stage(arm):
    model(arm)
    z = isolated(base)
    z.ROOT, z.ARMS = ROOT, {PANEL: ORDER}
    z.runner = runner() if arm in MUTED else native
    z.gain = SimpleNamespace(**vars(base.gain))
    z.gain.BASE, z.gain.RESET = OPEN, RESTORE
    z.gain.adapter = model
    z.gain.head = lambda _: base.prior.HEAD
    z.fit, z.spec = fit, spec
    check = z.checked

    @cache
    def checked(panel, name, file=None):
        if panel != PANEL or (name != arm and (arm, name) != (RESTORE, OPEN)):
            raise ValueError("Mixed continuation requests")
        result = check(panel, name, file)
        validate(name, result, prior.stage().checked(panel, model(name)))
        return result

    z.checked = checked
    return z


def jobs():
    from campaign import Work

    yield Work(
        "selector-tail-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (native.BUILD,),
    )
    deps = [BUILD, prior.stage().marker(PANEL, fit.RESET)]
    for arm in ORDER:
        path = stage(arm).marker(PANEL, arm)
        yield Work(
            "selector-tail-" + arm,
            path,
            (*fit.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        if arm == "build":
            runner().instrument().build()
            runner().instrument().built()
            print("Checked continued-delivery intervention")
        else:
            stage(arm).run(PANEL, arm)
