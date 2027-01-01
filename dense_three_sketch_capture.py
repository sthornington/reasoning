"""Measure the small student's actual layer 13 inputs and four comparison channels."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_local_fit as local
import dense_three_offset_trace as earlier
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = local.runner.ROOT / "sketch"
READY, BUILD, EXE = ROOT / "states.json", ROOT / "native.json", ROOT / "observe"
data = earlier.data


def program():
    code = earlier.program()
    for a, b in (
        ("llama_model_n_layer(model) == 19", "llama_model_n_layer(model) == 15"),
        ('"l_out-18"', '"l_out-14"'),
        ('"ffn_swiglu-18"', '"ffn_swiglu-14"'),
    ):
        if code.count(a) != 1:
            raise ValueError("Unexpected late block")
        code = code.replace(a, b)
    return code


def config(arm, panel):
    if arm != local.prior.BASE or panel != data.TRAIN:
        raise ValueError("Only calibration states are allowed")
    cfg = local.config()
    return {
        "file": cfg["parents"][0],
        "head": cfg["head"],
        "trace": checksum(earlier.SCRIPT),
        "source": read(local.READY)["digest"],
    }


@cache
def stage():
    z = isolated(earlier)
    z.ROOT, z.BUILD, z.READY, z.EXE, z.SCRIPT = ROOT, BUILD, READY, EXE, SCRIPT
    z.program = program
    z.logic = SimpleNamespace(
        native=earlier.logic.native,
        MODEL=local.prior.BASE,
        compact=SimpleNamespace(
            config=config,
            TRANSFER=data.TRAIN,
            deployment=lambda: local.deployment(local.BASE),
        ),
        fit=SimpleNamespace(path=lambda arm: local.cut.head(local.cut.FULL)),
    )
    check = z.checked
    z.checked = lambda file=READY: check(file)
    return z


def jobs():
    from campaign import Work

    yield Work(
        "sketch-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (earlier.BUILD, local.READY),
    )
    yield Work(
        "sketch-inputs",
        READY,
        (*earlier.t.j.c.d.job().command[:-2], SCRIPT.name, "capture"),
        (BUILD, local.READY, data.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (task,) = sys.argv[1:]
        if task == "build":
            stage().instrument().build()
            stage().instrument().built()
            print("Verified 15-block comparison recorder")
        elif task == "capture":
            stage().run()
        else:
            raise ValueError("Unknown capture stage")
