"""Fit one residual projection shared by all layers and both uses of the token table."""

from pathlib import Path

import dense_stream_path_report as audit
from binding_portable import checksum
from width_study import read

p, path, c = audit.p, audit.path, audit.c
plan = p.plan
ROOT = p.ROOT / "basis"
DONE = ROOT / "basis.json"
SEED = 719553
LEFT, RIGHT = 4, 11
KEEP4, KEEP11 = ENDPOINTS = ("keep4", "keep11")
STATE, PAIR, DRIFT, PERM = FITS = ("states", "paired", "drift", "shuffle")
ORDER = ENDPOINTS + FITS
CUT = plan.CUT
FIT = path.N - path.CHECK


def config():
    return {
        "source": checksum(Path(__file__)),
        "taps": checksum(Path(path.__file__)),
        "views": checksum(Path(plan.codes.__file__)),
        "weights": read(p.DONE)["digest"],
        "parent": read(c.SEEN)["digest"],
        "students": [
            read(path.marker(k, audit.BASE))["digest"] for k in audit.fold.LAYOUTS
        ],
        "fit": FIT,
        "seed": SEED,
    }


def indices():
    import numpy as np

    full = np.arange(p.FULL).reshape(12, CUT)
    return full[[LEFT, RIGHT]].ravel(), np.delete(full, [LEFT, RIGHT], axis=0).ravel()


def drift_weights(errors, rng):
    import numpy as np

    if (
        errors.ndim != 1
        or len(errors) % 2
        or not np.isfinite(errors).all()
        or min(errors) < 0
    ):
        raise ValueError("Bad drift")
    w = np.ones(len(errors))
    w[np.argsort(errors, kind="stable")[len(errors) // 2 :]] = 2
    return w, rng.permutation(w)


def moment(x, w):
    import numpy as np

    if x.ndim != 2 or len(w) != len(x) or min(w) <= 0:
        raise ValueError("Bad observation")
    weighted = x * np.asarray(w)[:, None]
    scale = float(np.einsum("ij,ij", x, weighted))
    if not 0 < scale < 1e20:
        raise ValueError("Missing signal")
    return (x.T @ weighted) / scale


def covariances(raw, cuts, eps):
    import numpy as np

    if (
        raw.shape[0] != FIT
        or len(cuts) != 2
        or any(len(v) != FIT for v in cuts.values())
    ):
        raise ValueError("Only the calibration rows may enter the basis")
    mix, common = indices()
    by_arm = {a: np.zeros((2 * CUT, 2 * CUT)) for a in FITS}
    rng = np.random.default_rng(SEED)
    for i in range(52):
        x = raw[:, i * p.FULL : (i + 1) * p.FULL].astype(float)
        norm = np.sqrt(np.mean(x * x, axis=1) + eps)
        obs = plan.codes.views(x[:, mix] / norm[:, None])
        drift = []
        for k, v in cuts.items():
            cols = common - CUT * (common >= CUT * p.EXPECTED[k])
            z = x[:, common] - v[:, i * p.WIDTH + cols]
            drift.append([np.einsum("ij,ij->i", u, u) for u in plan.codes.views(z)])
        for j, u in enumerate(obs):
            weights, shuffle = drift_weights((drift[0][j] + drift[1][j]) * 0.5, rng)
            g = moment(u, np.ones(len(u)))
            if j < 4:
                by_arm[STATE] += g
            by_arm[PAIR] += g
            by_arm[DRIFT] += moment(u, weights)
            by_arm[PERM] += moment(u, shuffle)
        if i % 10 == 0:
            print("Shared fit", i + 1, flush=True)
    return by_arm


def rotate(g, gain):
    import numpy as np

    if g.shape != (len(gain), len(gain)) or len(gain) % 2 or not np.allclose(g, g.T):
        raise ValueError("Invalid shared covariance")
    eig, U = np.linalg.eigh(g)
    if eig[len(gain) // 2] <= 0:
        raise ValueError("Deficient span")
    U = U[:, len(gain) // 2 :]
    scales, R = np.linalg.eigh(U.T @ (gain[:, None] * U))
    U = U @ R
    U *= np.sign(U[np.argmax(np.abs(U), axis=0), np.arange(U.shape[1])])
    return U, scales


def validate(U, scales, gain):
    import numpy as np

    n = len(gain) // 2
    if (
        U.shape != (2 * n, n)
        or scales.shape != (n,)
        or not np.isfinite(gain).all()
        or not np.allclose(U.T @ U, np.eye(n), atol=1e-10, rtol=0)
        or not np.allclose(
            U.T @ (gain[:, None] * U), np.diag(scales), atol=1e-9, rtol=0
        )
    ):
        raise ValueError("Invalid rotation or final gain")


def path_for(a):
    if a not in ORDER:
        raise ValueError("Unexpected basis")
    return ROOT / (a + ".npy")


def checked(file=DONE):
    data = c.load(file, config())
    if (
        set(data) != set(ORDER)
        or len(set(data.values())) != len(ORDER)
        or any(checksum(path_for(a)) != d for a, d in data.items())
    ):
        raise ValueError("Missing or changed bases")
    return data


def read_basis(a, gain):
    import numpy as np

    z = np.load(path_for(a), allow_pickle=False)
    U, v = z[:-1], z[-1]
    validate(U, v, gain)
    return U, v


def fit():
    import numpy as np

    import bit_tensors

    if DONE.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    c.checked()
    c.verify_source()
    cuts = {}
    for k in audit.fold.LAYOUTS:
        path.checked(k, audit.BASE)
        raw, models = audit.paths(k)
        cuts[k] = models[audit.BASE][:FIT]
    q = bit_tensors.library().GGUFReader(str(c.BASE))
    eps = float(q.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    gain = plan.gains(q)[-1][indices()[0]].astype(float)
    g = covariances(raw[:FIT], cuts, eps)
    result = {}
    for a in ORDER:
        if a in ENDPOINTS:
            start = ENDPOINTS.index(a) * CUT
            U = np.eye(2 * CUT)[:, start : start + CUT]
            scales = gain[start : start + CUT]
        else:
            U, scales = rotate(g[a], gain)
        validate(U, scales, gain)
        np.save(path_for(a), np.vstack([U, scales]), allow_pickle=False)
        read_basis(a, gain)
        result[a] = checksum(path_for(a))
    if cfg != config():
        raise ValueError("Changed fit inputs")
    c.save(DONE, cfg, result, checked)
    print("Verified shared rotations", len(result), flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
