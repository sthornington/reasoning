"""A fixed low-rank projection with separate desired trajectories at fit time."""

import math
import random

from dense_route_fit import RIDGE

DUAL, ACTIVE, PERMUTE, MATCH = ARMS = ("dual", "active", "permuted", "matched")
SEED = 41073


def roles(n, permute=False):
    if n not in (256, 512):
        raise ValueError("Wrong panel")
    labels = [False] * (3 * n // 4) + [True] * (n // 4)
    if permute:
        random.Random(SEED).shuffle(labels)
    return labels


def weights(npos, labels, reference):

    if (
        npos not in (1, 6)
        or len(labels) not in (256, 512)
        or sum(labels) * 4 != len(labels)
    ):
        raise ValueError("Unbalanced roles")
    mass = [1.0] if npos == 1 else [0.5] + [0.1] * 5
    site = reference.new_tensor(mass)[:, None]
    task = reference.new_tensor([2 if b else 2 / 3 for b in labels])[None, :]
    return (site * task).sqrt()


def select(bare, active):
    import torch

    if (
        bare.ndim != 3
        or bare.shape != active.shape
        or len(bare) not in (1, 6)
        or bare.shape[1] != 768
        or not all(torch.isfinite(z).all() for z in (bare, active))
    ):
        raise ValueError("Bad endpoint states")

    def mix(a, b):
        n = 3 * a.shape[1] // 4
        return torch.cat((a[:, :n], b[:, n:]), dim=1)

    return mix(bare[:, :512], active[:, :512]), mix(bare[:, 512:], active[:, 512:])


def solve(a, d):
    """Use double precision on repeated prefixes. Validate again after casting."""
    import torch

    if a.ndim != 2 or d.ndim != 2 or len(a) != len(d) or not len(a):
        raise ValueError("Mismatched states")
    x, y = a.double(), d.double()
    gram = x @ x.T
    penalty = RIDGE * gram.diagonal().mean()
    if not penalty > 0:
        raise ValueError("No input energy")
    gram.diagonal().add_(penalty)
    coef = torch.cholesky_solve(y, torch.linalg.cholesky(gram))
    delta = (coef.T @ x).to(a.dtype)
    w = delta.double().T
    residual = x.T @ (x @ w - y) + penalty * w
    if (
        not torch.isfinite(residual).all()
        or torch.linalg.norm(residual) > 3e-3 * torch.linalg.norm(x.T @ y) + 1e-7
    ):
        raise ValueError("Unstable ridge solve")
    return delta


def fit(x, prior, permute=False):
    import torch

    if x.shape[1] != 512:
        raise ValueError("Training split required")
    labels = roles(512, permute)
    a = (x * weights(len(x), labels, x).unsqueeze(2)).flatten(0, 1)
    cancel = torch.tensor([not b for b in labels], device=x.device).repeat(len(x))
    z = a @ prior.T
    return prior + solve(a, -z * cancel[:, None])


def powers(x, rows, output):
    """Use the Gram of the output factors to measure the actual update."""
    import torch

    if (
        x.ndim != 3
        or rows.ndim != 2
        or output.ndim != 2
        or x.shape[-1] != rows.shape[-1]
        or output.shape[-1] != len(rows)
    ):
        raise ValueError("Incompatible factors")
    labels = roles(x.shape[1])
    scale = weights(len(x), labels, x)
    a = (x @ rows.T).double() * scale.double().unsqueeze(2)
    gram = output.double().T @ output.double()
    energy = ((a @ gram) * a).sum(-1)
    switch = 3 * x.shape[1] // 4
    totals = torch.stack((energy[:, :switch].sum(), energy[:, switch:].sum()))
    if not torch.isfinite(totals).all() or (totals < 0).any():
        raise ValueError("Invalid energy")
    return totals


def learn(bare, active, prior, output):
    import torch

    x, _ = select(bare, active)
    raw = {
        DUAL: fit(x, prior),
        ACTIVE: fit(active[:, :512], prior),
        PERMUTE: fit(x, prior, True),
    }
    mats = {key: val.half().float() for key, val in raw.items()}
    energy = lambda mat: float(powers(x, mat, output).sum())
    target = energy(mats[DUAL])
    ratio = math.sqrt(target / energy(prior))
    mats[MATCH] = (prior * ratio).half().float()
    actual = energy(mats[MATCH]) / target
    if abs(actual - 1) > 1e-3 or not all(
        torch.isfinite(z).all() for z in mats.values()
    ):
        raise ValueError("Energy control failed")
    return mats, [ratio, actual]


def checks(bare, active, prior, output, mats):
    _, test = select(bare, active)
    ref = powers(test, prior, output)
    if not (ref > 0).all():
        raise ValueError("Zero response")
    result = {}
    for key, mat in mats.items():
        ratio = powers(test, mat, output)[0] / ref[0]
        error = powers(test, mat - prior, output)[1] / ref[1]
        result[key] = [float(ratio), float(error)]
    return result
