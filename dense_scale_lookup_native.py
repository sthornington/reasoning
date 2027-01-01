"""Build the final input and score probe locally."""

from pathlib import Path

import dense_scale_lookup_inputs as p
from binding_portable import checksum

SCRIPT = Path(__file__)
CPP = SCRIPT.with_name("dense_scale_lookup.cpp")
BUILD = p.ROOT / "native.json"
EXE = p.ROOT / "last"


def config():
    return {"script": checksum(SCRIPT), "cpp": checksum(CPP), "build": p.c.h.built()}


def checked(file=BUILD):
    result = p.j.c.load(file, config())
    if checksum(EXE) != result:
        raise ValueError("Changed measurement binary")
    return result


def build():
    if BUILD.exists():
        return checked()
    p.ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    p.c.h.stage().z.RUNNER.build(CPP, EXE)
    p.j.c.save(BUILD, cfg, checksum(EXE), checked)


def job():
    from campaign import Work

    return Work(
        "lookup-final-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (p.c.h.BUILD,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
