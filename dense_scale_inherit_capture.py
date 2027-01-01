"""Capture aligned down inputs on the smaller, unedited Joint 14 deployment."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_shelter_fit as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

h, d, j, p = f.d.h, f.d, f.j, f.p
SCRIPT = Path(__file__)
ROOT = f.v.ROOT / "inherit"
SMALL = "joint14"
PROTECT = "protect"
PARTS = (p.TRAIN, PROTECT, p.TEST)


def reference(part):
    if part == PROTECT:
        return d.tr.stage().marker(SMALL)
    return p.marker(part)


@cache
def stage(part):
    if part not in PARTS:
        raise ValueError("Unknown proposal set")
    z = h.isolated()
    z.ROOT = ROOT / part
    z.ORDER = (SMALL,)
    z.N = {p.TRAIN: 188, p.TEST: 381, PROTECT: 672}[part]
    z.DUP = tuple(range(0, z.N, 24))
    z.exe = h.stage().exe

    def examples():
        if part == PROTECT:
            corpus = d.tr.inputs()
            seq = corpus["train"] + corpus["guards"]
        else:
            seq = [s[1] for s in f.v.sample(part)]
        if len(seq) != z.N or len(set(map(tuple, seq))) != z.N:
            raise ValueError("Changed aligned sample")
        return seq + [seq[i] for i in z.DUP]

    def config(m):
        return {
            "driver": checksum(SCRIPT),
            "template": checksum(h.SCRIPT),
            "capture": checksum(h.bridge.SCRIPT),
            "program": h.built(),
            "deployment": d.tr.deployment(m)[1],
            "aligned": read(reference(part))["digest"],
            "part": part,
            "prompts": digest(examples()),
        }

    if part == PROTECT:
        old = z.validate

        def validate(m, file):
            old(m, file)
            d.tr.stage().checked(m, verify=True)
            stride = d.tr.c.trace.stride(d.tr.c.W)
            size = h.p.VEC.size
            with h.p.trace(m).open("rb") as ref, file.open("rb") as view:
                for i in range(z.N):
                    k = i if i < 288 else i + 768
                    ref.seek(k * stride + h.p.SITE * size)
                    view.seek(i * z.stride(m) + 16 * h.width(m))
                    if ref.read(size) != view.read(size):
                        raise ValueError("Different layer 22 guard")

        z.validate = validate
    z.config, z.examples = config, examples
    return z


def jobs():
    from campaign import Work

    deps = [h.BUILD, d.tr.stage().marker(SMALL), f.old.READY]
    for part in PARTS:
        path = stage(part).marker(SMALL)
        yield Work(
            "inherit-input-" + part,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, part),
            (*deps, reference(part)),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        part = sys.argv[1]
        z = stage(part)
        z.ROOT.mkdir(parents=True, exist_ok=True)
        z.run(SMALL)
