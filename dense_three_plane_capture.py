"""Capture block 14 immediately before the comparison write, on training histories only."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_relearn_capture as old
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = old.ROOT / "readout"
BUILD, EXE = ROOT / "native.json", ROOT / "measure"
ORDER = old.ORDER
W = old.ref.W
STRIDE = old.ref.STRIDE + 4 * W


def program():
    code = old.original.program()
    for a, b in (
        (
            "    int stage=0, point=0;",
            "    std::array<float,width> residual{};\n    int stage=0, point=0;",
        ),
        (
            "        ggml_backend_tensor_get(t,r.data(),0,sizeof(r));",
            """        ggml_backend_tensor_get(t,r.data(),0,sizeof(r));
        for(float x:r) check(std::isfinite(x),"Nonfinite final state");
        b.residual=r;""",
        ),
        (
            "sizeof(bridge.coordinates));",
            """sizeof(bridge.coordinates));
        raw.write(reinterpret_cast<const char*>(bridge.residual.data()),sizeof(bridge.residual));""",
        ),
    ):
        if code.count(a) != 1:
            raise ValueError("Unknown comparison write")
        code = code.replace(a, b)
    return code


def marker(a):
    if a not in ORDER:
        raise ValueError("Unknown physical student")
    return ROOT / (a + ".json")


@cache
def recorder():
    z = isolated(old.ref)
    z.ROOT, z.BUILD, z.EXE, z.SCRIPT = ROOT, BUILD, EXE, SCRIPT
    z.program = program
    return z.instrument()


def config(a):
    return {
        **old.config(a),
        "new": checksum(SCRIPT),
        "instrument": recorder().built(),
        "prior": read(old.marker(a))["digest"],
    }


@cache
def stage(a):
    z = isolated(old.ref)
    z.ROOT, z.BUILD, z.READY, z.EXE, z.SCRIPT = ROOT, BUILD, marker(a), EXE, SCRIPT
    z.N, z.STRIDE = old.N, STRIDE
    z.REPEATS = z.t.b.d.source.repeats(z.N)
    z.logic = old.stage(a).logic
    z.data = SimpleNamespace(
        TRAIN=old.data.TRAIN, checked=lambda: {old.data.TRAIN: old.inputs()}
    )
    z.config = lambda: config(a)
    check = z.checked

    def verified(file=z.READY):
        path = check(file)
        prior = old.stage(a).checked()
        with path.open("rb") as fresh, prior.open("rb") as previous:
            for _ in range(z.N + len(z.REPEATS)):
                if fresh.read(STRIDE)[: old.ref.STRIDE] != previous.read(
                    old.ref.STRIDE
                ):
                    raise ValueError("Block 13 changed while measuring its destination")
        return path

    z.checked = verified
    return z


def jobs():
    from campaign import Work

    yield Work(
        "readout-capture-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (old.original.BUILD,),
    )
    for a in ORDER:
        yield Work(
            "readout-capture-" + a,
            marker(a),
            (*old.ref.t.j.c.d.job().command[:-2], SCRIPT.name, a),
            (BUILD, old.marker(a)),
        )


def run(a):
    ROOT.mkdir(exist_ok=True, parents=True)
    if a == "build":
        recorder().build()
        recorder().built()
        return
    if not marker(a).exists():
        with old.trial.trial.active(a):
            stage(a).run()
    stage(a).checked()
    print("Verified paired states immediately before the comparison write", a, old.N)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (name,) = sys.argv[1:]
        run(name)
