"""Calibrate the downstream score response to twelve orthogonal perturbations."""

import sys
from pathlib import Path

import dense_scale_context_fit as ctx
from binding_portable import checksum
from skills_probe import digest
from width_study import read

d = ctx.d
p, tr, j = d.p, d.tr, d.j
native = p.native
SCRIPT = Path(__file__)
ROOT = ctx.ROOT / "response"
SETUP = ROOT / "basis.json"
RANK = d.s.RANK
N = 288
DUP = tuple(range(0, N, 48))
AXES = ("axes0", "axes3", "axes6", "axes9")
CHECK = "mixtures"
MODES = (*AXES, CHECK)
SEED = 261231


def marker(name):
    if name not in MODES:
        raise ValueError("Unknown perturbation")
    return ROOT / (name + ".json")


def baseline(verify=False):
    old = tr.stage().checked(d.SOURCE, verify=verify)["rows"][:N]
    if (
        len(old) != N
        or len(tr.inputs()["train"]) != N
        or len(tr.questions("train")) != N
    ):
        raise ValueError("Changed training panel")
    return old


def config():
    return {
        "driver": checksum(SCRIPT),
        "basis": read(ctx.READY)["digest"],
        "trace": read(tr.stage().marker(d.SOURCE))["digest"],
        "features": read(d.h.stage().marker(d.SOURCE))["digest"],
        "inputs": digest(tr.inputs()["train"]),
        "file": tr.deployment(d.SOURCE)[1],
        "native": native.built(),
        "replay": checksum(p.SCRIPT),
        "rank": RANK,
        "seed": SEED,
    }


def coordinates(left, right):
    import numpy as np

    u, s, v = np.linalg.svd(right, full_matrices=False)
    if not np.all((s > 0.9) & (s < 1.1)):
        raise ValueError("Degenerate output map")
    # Symmetric square root makes this basis independent of SVD signs and order.
    root = (u * s) @ u.T
    basis = u @ v
    mapped = left @ root
    if not np.allclose(
        basis @ basis.T, np.eye(len(basis)), atol=1e-10
    ) or not np.allclose(root @ basis, right, atol=1e-10):
        raise ValueError("Changed response")
    return mapped, basis, root


def inputs():
    import numpy as np

    import bit_tensors

    x, _, state, _, _ = d.measured("train")
    gg = bit_tensors.library()
    mats = ctx.matrices(gg, ctx.QUIET)
    left, basis, root = coordinates(*d.weights(mats))
    z = x[:, -1] @ left
    step = float(np.sqrt(np.mean(z * z)))
    if len(z) != N or not 0 < step < np.inf or z.shape != (N, 12):
        raise ValueError("Bad input size")
    return mats, left, basis, root, state, z, step


def mixtures(z):
    import numpy as np

    vec = np.random.default_rng(SEED).normal(size=z.shape)
    vec *= np.linalg.norm(z, axis=1, keepdims=True) / np.linalg.norm(
        vec, axis=1, keepdims=True
    )
    return z, np.roll(z, 1, axis=1), vec


def save(path, state, arms):
    import numpy as np

    if state.shape != (N, tr.f.W) or len(arms) != 6:
        raise ValueError("Six displacements per prompt")
    values = np.stack([state, *(state + v for v in arms)], axis=1).astype("<f4")
    if not np.isfinite(values).all() or not np.array_equal(values[:, 0], state):
        raise ValueError("Invalid overwrite")
    temp = path.with_suffix(".partial")
    with temp.open("wb") as f:
        values.tofile(f)
        values[list(DUP)].tofile(f)
    temp.replace(path)
    return checksum(path)


def patch(name):
    return marker(name).with_suffix(".input.bin")


def prepared(file=SETUP, verify=False):
    doc = j.c.load(file, config())
    if set(doc["patches"]) != set(MODES) or not 0 < doc["step"] < float("inf"):
        raise ValueError("Invalid intervention manifest")
    for name, sha in doc["patches"].items():
        if (
            patch(name).stat().st_size != (N + len(DUP)) * 7 * p.VEC.size
            or verify
            and checksum(patch(name)) != sha
        ):
            raise ValueError("Changed perturbations")
    return doc


def prepare():
    if SETUP.exists():
        return prepared(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    ctx.checked(verify=True)
    d.provenance()
    _, _, basis, _, state, z, step = inputs()
    out = {}
    for k, name in enumerate(AXES):
        deltas = basis[3 * k : 3 * k + 3] * step
        out[name] = save(patch(name), state, [s * v for v in deltas for s in (1, -1)])
    out[CHECK] = save(
        patch(CHECK), state, [s * (v @ basis) for v in mixtures(z) for s in (1, -1)]
    )
    j.c.save(SETUP, cfg, {"patches": out, "step": step}, lambda f: prepared(f, True))
    print("Checked twelve directions and three mixtures", N, step, flush=True)


def replay_config(name):
    return {
        "driver": checksum(SCRIPT),
        "basis": read(SETUP)["digest"],
        "patch": prepared()["patches"][name],
        "name": name,
    }


def validate(dest, file, cfg):
    data = j.c.load(file, cfg)
    path = dest.with_suffix(".bin")
    if not 0 < data["seconds"] < 3600 or checksum(path) != data["hash"]:
        raise ValueError("Changed directional replay")
    return p.decode(path.read_bytes(), baseline(), DUP)


def checked(name, file=None):
    dest = marker(name)
    return validate(dest, file or dest, replay_config(name))


def execute(dest, change, sha, cfg, check):
    if dest.is_file():
        return check(dest)
    before = baseline(True)
    w, ref, paths = tr.deployment(d.SOURCE)
    tr.r.t.a.verify(ref, paths)
    ids = tr.inputs()["train"]
    if checksum(change) != sha:
        raise ValueError("Changed activation input")
    tmp, seconds = tr.c.base.native.execute(
        w, paths, ids + [ids[k] for k in DUP], native.EXE, dest, extra=(str(change),)
    )
    if checksum(change) != sha:
        raise ValueError("Changed input during intervention")
    p.decode(tmp.read_bytes(), before, DUP)
    tr.r.t.a.verify(ref, paths)
    raw = dest.with_suffix(".bin")
    tmp.replace(raw)
    j.c.save(dest, cfg, {"seconds": seconds, "hash": checksum(raw)}, check)
    print("Verified response replay", dest.stem, N, round(seconds, 2), flush=True)


def run(name):
    cfg = replay_config(name)
    execute(marker(name), patch(name), cfg["patch"], cfg, lambda f: checked(name, f))


def jobs():
    from campaign import Work

    deps = [ctx.READY, ctx.HELD, native.BUILD]
    yield Work(
        "response-axes",
        SETUP,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--response-probe"),
        tuple(deps),
    )
    deps.append(SETUP)
    for name in MODES:
        dest = marker(name)
        yield Work(
            "response-" + name,
            dest,
            (*j.c.d.job().command[:-2], SCRIPT.name, name),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            prepare()
        else:
            run(sys.argv[1])
