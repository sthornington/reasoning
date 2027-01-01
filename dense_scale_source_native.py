"""Build and verify the private layer 22 exchange executable."""

from pathlib import Path

import dense_scale_shelter_fit as fit
from binding_portable import checksum

SCRIPT = Path(__file__)
CPP = SCRIPT.with_name("dense_scale_source_swap.cpp")
ROOT = fit.ROOT / "source"
BUILD = ROOT / "build.json"
EXE = ROOT / "exchange"


def config():
    return {
        "driver": checksum(SCRIPT),
        "program": checksum(CPP),
        "parent": fit.d.h.built(),
    }


def checked(file=BUILD):
    value = fit.j.c.load(file, config())
    if value != checksum(EXE):
        raise ValueError("Changed executable")
    return value


def build():
    if BUILD.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    fit.d.h.stage().z.RUNNER.build(CPP, EXE)
    fit.j.c.save(BUILD, cfg, checksum(EXE), checked)


def job():
    from campaign import Work

    return Work(
        "source-swap-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (fit.d.h.BUILD,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
