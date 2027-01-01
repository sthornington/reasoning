"""Export four supervised rotations of the fixed intervention, then measure their effects."""

import math
import sys
from pathlib import Path

import dense_scale_response_solve as solve
from binding_portable import checksum
from width_study import read

probe = solve.probe
ctx, d, j = probe.ctx, probe.d, probe.j
c, f, tr = d.c, d.f, d.tr
SCRIPT = Path(__file__)
ROOT = probe.ROOT / "files"
READY = ROOT / "training.json"
HELD = ROOT / "verified.json"
INJECT = ROOT / "directions.bin"
EDITED = solve.EDITS
ARMS = solve.ARMS
ZERO, COPY, REF = ctx.ZERO, ctx.COPY, ctx.QUIET
REFERENCES = ZERO, COPY, REF


def files(m):
    if m in REFERENCES:
        return ctx.files(m)
    if m not in EDITED:
        raise ValueError("Unregistered update")
    return ctx.files(REF)[0], ROOT / (m + ".lora.gguf")


def deployment(m):
    if m in (c.BASE, c.RESET, *REFERENCES):
        return ctx.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def config():
    return {
        "driver": checksum(SCRIPT),
        "solver": checksum(solve.SCRIPT),
        "program": checksum(probe.SCRIPT),
        "reader": checksum(ctx.SCRIPT),
        "teacher": read(solve.t.marker(solve.t.s.TRAIN))["digest"],
        "targets": checksum(solve.teacher_fit.SCRIPT),
        "basis": read(probe.SETUP)["digest"],
        "axes": [read(probe.marker(name))["digest"] for name in probe.MODES],
        "writer": checksum(Path(d.b.a.__file__)),
    }


def store(gg, m, base, left):
    path = files(m)[1]
    d.b.a.write(gg, path, ctx.modify(base, left))
    book = gg.GGUFReader(str(path))
    if book.fields["adapter.lora.alpha"].contents() != d.b.a.ALPHA:
        raise ValueError("Changed rank scaling")
    return ctx.confirm(base, {q.name: q.data for q in book.tensors})


def build():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    step = probe.prepared(verify=True)["step"]
    gg = bit_tensors.library()
    ref = ctx.checked(verify=True)["refs"][REF]
    base, mapped, basis, root, state, z, scale = probe.inputs()
    if not math.isclose(step, scale, rel_tol=1.0e-9):
        raise ValueError("Changed calibration")
    qs = tr.questions("train")
    before, grad, pairs = solve.effects(qs, step)
    linear = solve.linear_tests(grad, before, pairs, z)
    rotations, info, truth = solve.fit(qs, before, grad, z)
    x = d.measured("train")[0][:, -1]
    right = d.weights(base)[1]
    coords = {REF: z, COPY: x @ d.weights(ctx.matrices(gg, COPY))[0] @ root}
    refs, errors = {}, {}
    for name in EDITED:
        ideal = mapped @ rotations[name]
        A = ideal @ np.linalg.inv(root)
        actual = store(gg, name, base, A)
        coords[name] = x @ actual @ root
        errors[name] = solve.compare_write(ideal, actual @ root, z, coords[name])
        if not np.allclose(coords[name] @ basis, (x @ actual) @ right, atol=1.0e-9):
            raise ValueError("Changed output basis")
        refs[name] = {**ref, "adapter": checksum(files(name)[1])}
    interventions = [coords[m] @ basis for m in solve.DIAGNOSTIC]
    patch = probe.save(INJECT, state, interventions)
    predictions = {}
    for name, v in coords.items():
        delta = (v * grad).sum(axis=1)
        predictions[name] = [
            float(solve.weights(before, truth) @ delta),
            *solve.statistic(qs, before, delta, truth),
        ]
    doc = {
        "axes": linear,
        "fit": info,
        "refs": refs,
        "errors": errors,
        "patch": patch,
        "predictions": predictions,
    }
    j.c.save(READY, cfg, doc, lambda path: checked(path, True))
    print("Verified fixed-size rotations", info, errors, flush=True)


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    ref = ctx.checked()["refs"][REF]
    if (
        set(doc["refs"]) != set(EDITED)
        or set(doc["errors"]) != set(EDITED)
        or set(doc["fit"]) != set(EDITED[:-1])
        or set(doc["predictions"]) != set(solve.DIAGNOSTIC)
        or len({ref["adapter"], *(v["adapter"] for v in doc["refs"].values())}) != 5
    ):
        raise ValueError("Missing rotation")
    for m, v in doc["refs"].items():
        if {**v, "adapter": ref["adapter"]} != ref or sum(
            p.stat().st_size for p in files(m)
        ) != ref["bytes"]:
            raise ValueError("Unexpected deployment change")
        if verify:
            tr.r.t.a.verify(v, files(m))
        if not all(0 <= x < 0.01 for x in doc["errors"][m]):
            raise ValueError("Excessive rounding")
    if doc["fit"][solve.AIM][0] != probe.N or not all(
        0 <= v[0] <= probe.N and 0 < v[1] < math.inf and 0 <= v[2] <= 1
        for v in doc["fit"].values()
    ):
        raise ValueError("Invalid votes or objective")
    if set(doc["axes"]) != {"evidence", "cycle", "random"}:
        raise ValueError("Missing test")
    for tests in doc["axes"].values():
        if len(tests) != 3 or any(
            not (
                0 <= err < math.inf
                and abs(sim) <= 1.00000001
                and 0 <= hit <= n == probe.N
            )
            for err, sim, hit, n in tests
        ):
            raise ValueError("Missing direction check")
    if verify and checksum(INJECT) != doc["patch"]:
        raise ValueError("Changed replay")
    return doc


def trial_config():
    return {
        "script": checksum(SCRIPT),
        "files": read(READY)["digest"],
        "native": probe.native.built(),
        "order": list(solve.DIAGNOSTIC),
    }


def tested(file=HELD):
    rec = probe.validate(HELD, file, trial_config())
    first = probe.checked(probe.CHECK)
    if any(a[0] != b[0] or a[3] != b[2] for a, b in zip(rec, first, strict=True)):
        raise ValueError("Evidence replay failed to match")
    return rec


def replay():
    data = checked(verify=True)
    probe.execute(HELD, INJECT, data["patch"], trial_config(), tested)


def jobs():
    from campaign import Work

    deps = (
        solve.t.marker(solve.t.s.TRAIN),
        probe.SETUP,
        *(probe.marker(k) for k in probe.MODES),
    )
    yield Work(
        "response-distill",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--response-fit"),
        deps,
    )
    yield Work(
        "response-orient",
        HELD,
        (*j.c.d.job().command[:-2], SCRIPT.name, "replay"),
        (READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            build()
        else:
            replay()
