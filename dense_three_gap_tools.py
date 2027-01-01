"""Run self-directed evidence and matched reading after cutting the late blocks."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_gap_trial as trial
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

cut = trial.cut
old = trial.control.prior.earlier
driver = old.x
SCRIPT = Path(__file__)
ROOT = cut.ROOT / "evidence"
BUILD, EXE = ROOT / "native.json", ROOT / "short"
ORDER = (cut.FULL, cut.FAR, cut.CUT, cut.CUT_FAR, cut.RESET)


def program():
    code = driver.program(driver.t.TOOLS)
    for a, b in (
        ("llama_model_n_layer(model) == 19", "llama_model_n_layer(model) == 15"),
        ('"l_out-18"', '"l_out-14"'),
        ('"ffn_swiglu-18"', '"ffn_swiglu-14"'),
    ):
        if code.count(a) != 1:
            raise ValueError("Changed tool runner")
        code = code.replace(a, b)
    return code


@cache
def instrument():
    z = isolated(trial.control.logic.native)
    z.ROOT, z.EXE, z.BUILD, z.SCRIPT, z.program = ROOT, EXE, BUILD, SCRIPT, program
    built = z.built
    z.built = lambda file=BUILD: built(file)
    return z


def binary(arm):
    if arm not in ORDER:
        raise ValueError("Unknown evidence file")
    return EXE if arm in cut.SHORT else driver.stage().binary(driver.t.TOOLS)


def config(arm):
    info = cut.checked()
    expected = (
        info["heads"][cut.FAR]
        if arm in (cut.FAR, cut.CUT_FAR)
        else cut.config()["gain"]
    )
    if checksum(cut.head(arm)) != expected:
        raise ValueError("Changed output weights")
    instrument().built()
    driver.stage().built()
    return {
        "script": checksum(SCRIPT),
        "session": checksum(old.SCRIPT),
        "audit": checksum(old.audit.SCRIPT),
        "files": read(cut.READY)["digest"],
        "arm": arm,
        "model": cut.deployment(arm)[1],
        "head": expected,
        "exe": checksum(binary(arm)),
        "benchmark": driver.d.tools.old.config(old.t.base.b.MAIN),
        "checked": read(trial.marker(trial.PILOT, cut.RESET))["digest"],
    }


@cache
def stage(short):
    z = isolated(old)
    z.ROOT, z.ORDER, z.config = ROOT, ORDER, config
    z.fit = SimpleNamespace(BASE=cut.FULL, RESET=cut.RESET, path=cut.head)
    z.deployment = lambda arm: (*cut.deployment(arm)[:3], arm)
    # Each executable has a different layer count. The saved reference and
    # restored file both use the original executable.
    native = SimpleNamespace(
        TOOLS=driver.t.TOOLS, binary=lambda mode: binary(cut.CUT if short else cut.FULL)
    )
    z.x = SimpleNamespace(d=driver.d, stage=lambda: native)
    return z.stage()


def marker(arm):
    return stage(arm in cut.SHORT).marker(arm)


def jobs():
    from campaign import Work

    yield Work(
        "delivery-tool-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (driver.BUILD, cut.READY),
    )
    deps = [
        BUILD,
        trial.marker(trial.PILOT, cut.RESET),
        trial.budget.marker(trial.budget.TOOLS, cut.RESET),
    ]
    for arm in ORDER:
        dest = marker(arm)
        yield Work(
            "delivery-tool-" + arm,
            dest,
            (*cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        if arm == "build":
            instrument().build()
            instrument().built()
            print("Verified short tool runner")
        else:
            stage(arm in cut.SHORT).run(arm)
