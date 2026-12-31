"""Fit one static input matrix per adapter site for two different activation populations."""

import math
from pathlib import Path

import dense_joint_sort as e
from binding_portable import checksum
from width_study import read

j, cap, c = e.j, e.cap, e.c
ROOT = j.ROOT / "input-sort"
DONE = ROOT / "identities.json"
SCRIPT = Path(__file__)
FIT, SHUFFLE, CENTER, SOFT = METHODS = ("input", "shuffle", "center", "soft")
EDITS = METHODS[:3]
RESTORE = j.RESTORE
WIDTHS = j.WIDTHS
WIDE, NARROW = WIDTHS
d = j.d
SAMPLED = (0, 2, 3, 4, 5)
WEIGHTS = (0.5, 0.125, 0.125, 0.125, 0.125)
SEED = 185123
RIDGE = 0.03


def key(w, m):
    if w not in WIDTHS or m not in (*EDITS, RESTORE):
        raise ValueError("Unknown input edit")
    return w + "-" + m


def files(w, m):
    stem = key(w, m)
    model, adapter = j.files(w, j.JOINT)
    return model, adapter if m == RESTORE else ROOT / (stem + ".gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "archive": e.config(),
        "originals": read(e.DONE)["digest"],
        "labels": SEED,
        "ridge": RIDGE,
        "positions": list(SAMPLED),
        "weights": list(WEIGHTS),
        "panels": c.d.PIN,
        "target": j.JOINT,
    }


def labels():
    import numpy as np

    gen = np.random.default_rng(SEED)
    real = np.arange(512) >= 384
    control = np.zeros(512, dtype=bool)
    take = gen.choice(128, 32, replace=False)
    for k in (0, 128, 256):
        control[k + take] = True
    control[384 + gen.choice(128, 32, replace=False)] = True
    if sum(real & control) != 32 or sum(control) != 128:
        raise ValueError("Unbalanced control")
    return {FIT: real, SHUFFLE: control}


def project(x, u):
    return x - (x @ u)[:, None] * u


def train(x, start, old, joint, roles):
    """Recover four rows by solving against the same Gram matrix with two weightings."""
    import numpy as np

    n = x.shape[1]
    if (
        x.shape != (5, n, old.shape[1])
        or joint.shape != old.shape
        or old.shape[0] != 4
        or start.shape != (n, old.shape[1])
        or set(roles) != {FIT, SHUFFLE}
    ):
        raise ValueError("Wrong calibration shape")
    direction = np.mean(start, axis=0, dtype=float)
    u = direction / np.linalg.norm(direction)
    center = joint + 0.5 * project(old - joint, u)
    flat = x.reshape(5 * n, -1).astype(float)
    norm = np.linalg.norm(flat, axis=1)
    if not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError("Unusable history")
    flat /= norm[:, None]
    a = project(flat, u)
    gram = a @ a.T
    solutions = {CENTER: center}
    for name, role in roles.items():
        if role.shape != (n,) or role.dtype != bool or role.sum() * 4 != n:
            raise ValueError("Wrong class weights")
        w = (
            5 * np.array(WEIGHTS)[:, None] * np.where(role, 2.0, 2.0 / 3.0)[None, :]
        ).ravel()
        y = (
            flat @ (joint - center).T
            + (flat @ (old - joint).T) * np.tile(role, 5)[:, None]
        )
        system = gram.copy()
        system.flat[:: len(w) + 1] += RIDGE / w
        coef = np.linalg.solve(system, y)
        change = coef.T @ a
        residual = (w[:, None] * (a @ change.T - y)).T @ a + RIDGE * change
        if (
            not np.isclose(w.mean(), 1.0)
            or not np.allclose(change @ u, 0.0, atol=1e-8)
            or np.linalg.norm(residual) > 1e-7 * (1 + np.linalg.norm(y))
        ):
            raise ValueError("Unsatisfied normal equations")
        solutions[name] = center + change
    values = {k: v.astype("<f2") for k, v in solutions.items()}
    if any(
        not np.isfinite(v).all() or not np.allclose((v - joint) @ u, 0.0, atol=1e-8)
        for v in solutions.values()
    ):
        raise ValueError("Changed shared response")
    return values


def energy(a):
    import numpy as np

    return float(np.asarray(WEIGHTS) @ np.sum(a * a, axis=-1).mean(axis=1))


def evaluate(x, first, old, joint, out, methods):
    import numpy as np

    _, r = np.linalg.qr(out.astype(float), mode="reduced")

    def pred(diff):
        m = r @ diff
        return (
            (x.reshape(-1, x.shape[-1]) @ m.T).reshape(5, len(first), 4),
            first @ m.T,
        )

    target, base = pred(joint - old)
    work = slice(0, 192)
    tool = slice(192, 256)
    den = [energy(target[:, i]) for i in (work, tool)]
    ref = float(np.mean(np.sum(base * base, axis=1)))
    if min(den) <= 0:
        raise ValueError("Indistinguishable targets")
    results = {}
    for name, v in methods.items():
        response, opening = pred(v.astype(float) - old)
        results[name] = [
            energy((response - target)[:, work]) / den[0],
            energy(response[:, tool]) / den[1],
            float(np.mean(np.sum((opening - base) ** 2, axis=1))),
        ]
    return {"errors": results, "reference": ref}


def averages(sites):
    return {
        name: [sum(r["errors"][name][i] for r in sites) / len(sites) for i in range(3)]
        for name in METHODS
    }


def passes(avg):
    return all(
        avg[FIT][i] < avg[m][i] for m in (CENTER, SHUFFLE) for i in range(2)
    ) and sum(avg[FIT][:2]) < sum(avg[SOFT][:2])


def checked(file=DONE, verify=False):
    data = c.load(file, config())
    sites = data["sites"]
    if [r["layer"] for r in sites] != list(e.SITES):
        raise ValueError("Wrong order")
    for site in sites:
        if (
            set(site["errors"]) != set(METHODS)
            or not 0 <= site["reference"] < math.inf
            or any(
                len(v) != 3 or not all(0 <= a < math.inf for a in v)
                for v in site["errors"].values()
            )
        ):
            raise ValueError("Invalid energies")
    eligible = passes(averages(sites))
    if data["pass"] is not eligible:
        raise ValueError("Wrong decision")
    exported = data["files"]
    if set(exported) != {
        key(w, m) for w in WIDTHS for m in (EDITS if eligible else ())
    }:
        raise ValueError("Unexpected exported files")
    if eligible:
        known = j.checked(verify=verify)
        for w in WIDTHS:
            src = known[j.key(w, j.JOINT)]
            seen = {src["adapter"]}
            for k in EDITS:
                dest = exported[key(w, k)]
                model, adapter = files(w, k)
                sha = dest["adapter"]
                if (
                    dest != {**src, "adapter": sha}
                    or sha in seen
                    or model.stat().st_size + adapter.stat().st_size != src["bytes"]
                    or (verify and checksum(adapter) != sha)
                ):
                    raise ValueError("Incorrect deployment")
                seen.add(sha)
    return data


def run():
    import numpy as np

    import bit_tensors

    if DONE.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    e.checked(verify=True)
    src = j.checked(verify=True)
    cap.wide.checked()
    cap.wide.native.checked()
    if {v[0] for v in c.d.inputs()} != {1} or cap.adapter(cap.WIDE) != j.files(
        WIDE, j.RESTORE
    )[1]:
        raise ValueError("Unexpected traces")
    gg = bit_tensors.library()
    old, joint = (j.load(gg, j.files(WIDE, v)[1]) for v in (j.RESTORE, j.JOINT))
    soft = j.load(gg, e.files(WIDE, e.SOFT)[1])
    traces = cap.data(cap.WIDE, cap.ON)
    rows = {k: {} for k in EDITS}
    sites = []
    for layer in e.SITES:
        left, right = cap.p.f.names(layer)
        if any(not np.array_equal(old[right], v[right]) for v in (joint, soft)):
            raise ValueError("Output mismatch")
        x = cap.f.s.ordered(*traces, layer)
        early, rest = joint[left].astype(float), old[left].astype(float)
        # Neither the held-out histories nor their labels enter the solve.
        learned = train(x[list(SAMPLED), :512], x[1, :512], rest, early, labels())
        for k, v in learned.items():
            rows[k][left] = v
        site = evaluate(
            x[list(SAMPLED), 512:],
            x[1, 512:],
            rest,
            early,
            old[right],
            {**learned, SOFT: soft[left]},
        )
        sites.append({"layer": layer, **site})
        print("Checked", layer, *[round(v, 4) for v in site["errors"][FIT]], flush=True)
    avg = averages(sites)
    saved = {}
    print("Mean check errors", avg, flush=True)
    if passes(avg):
        for w in WIDTHS:
            for k in EDITS:
                base = j.files(w, j.JOINT)[1]
                target = files(w, k)[1]
                sha = e.write(gg, base, target, rows[k])
                saved[key(w, k)] = {**src[j.key(w, j.JOINT)], "adapter": sha}
                if w == NARROW:
                    wide = j.load(gg, files(WIDE, k)[1])
                    narrow = j.load(gg, target)
                    if any(
                        v.tobytes() != narrow[t].tobytes()
                        for t, v in wide.items()
                        if t.endswith(".lora_a")
                    ):
                        raise ValueError("Transfer changed input rows")
    c.save(
        DONE,
        cfg,
        {"sites": sites, "pass": passes(avg), "files": saved},
        lambda a: checked(a, True),
    )
    print("Verified", len(saved), "exports", flush=True)


def job():
    from campaign import Work

    return Work(
        "input-sort-fit",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--input-sort"),
        (e.DONE, j.DONE, cap.wide.SEEN, cap.wide.native.SEEN),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
