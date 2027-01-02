"""Trade one bit between two columns only while estimated distortion falls."""

import array
import json
import math
from pathlib import Path

import dense_reasoning_noise as n
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
b, r, z = n.b, n.r, n.z
ROOT = n.ROOT / "trades"
DONE = ROOT / "fit.json"
LIVE, SIGNAL, BOTH, SHAM = ARMS = ("live", "signal", "balanced", "random")


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Unknown precision allocation")
    return ROOT / (arm + ".i16")


def config():
    n.checked()
    return {
        "script": checksum(SCRIPT),
        "inputs": n.config(),
        "source": read(n.DONE)["digest"],
        "arms": list(ARMS),
    }


def exact(loss):
    """Minimize cost at net zero bits, allowing nonconvex per-column errors."""
    import numpy as np
    import torch

    n = loss.shape[1]
    steps = np.zeros((n, n + 1), dtype=np.int8)
    zero = n // 2 + 1
    state = np.full(n + 3, np.inf)
    state[zero] = 0.0
    for i, (low, same, high) in enumerate(loss.double().numpy().T):
        span = min(i + 1, n - 1 - i)
        a, c = zero - span, zero + span + 1
        up = state[a - 1 : c - 1] + high
        down = state[a + 1 : c + 1] + low
        unchanged = state[a:c] + same
        better = np.minimum(up, down) < unchanged
        steps[i, : c - a] = np.where(better, np.where(up < down, 1, -1), 0)
        state[a:c] = np.minimum(np.minimum(up, down), unchanged)
    changes = np.zeros(n, dtype=np.int8)
    balance = 0
    for i in range(n - 1, -1, -1):
        changes[i] = steps[i, balance + min(i + 1, n - 1 - i)]
        balance -= int(changes[i])
    if balance:
        raise ValueError("Unbalanced bit trades")
    ids = torch.from_numpy(np.argsort(-changes, kind="stable")).long()
    k = int((changes == 1).sum())
    if not math.isclose(
        cost(loss.double(), ids, k), state[zero], rel_tol=1e-9, abs_tol=1e-13
    ):
        raise ValueError("Unequal reconstructed cost")
    return ids, k


def exchange(loss):
    import torch

    if (
        loss.ndim != 2
        or len(loss) != 3
        or not torch.isfinite(loss).all()
        or loss.min() < 0
    ):
        raise ValueError("Invalid loss")
    savings = loss[1] - loss[2]
    price = loss[0] - loss[1]
    # For diminishing returns the best available upgrade and cheapest
    # downgrade cannot require the same column. Verify before using it.
    if (savings > price).any():
        return exact(loss)
    count = loss.shape[1] // 2
    high = savings.argsort(descending=True, stable=True)[:count]
    low = price.argsort(stable=True)[:count]
    k = int((savings[high] > price[low]).sum())
    high, low = high[:k], low[:k]
    keep = torch.ones(loss.shape[1], dtype=torch.bool)
    keep[high] = False
    keep[low] = False
    ids = torch.cat((high, torch.nonzero(keep).ravel(), low))
    if ids.numel() != loss.shape[1]:
        raise ValueError("Overlapping trades")
    return ids, k


def cost(loss, order, k):
    size = order.numel()
    return (
        loss[2, order[:k]].sum()
        + loss[1, order[k : size - k]].sum()
        + loss[0, order[size - k :]].sum()
    ).item()


def validate_layer(row):
    if set(row) != set(ARMS) or row[BOTH][0] != row[SHAM][0]:
        raise ValueError("Invalid trade layout")
    for arm, (k, u, v) in row.items():
        if (
            type(k) is not int
            or not 0 <= k <= r.WIDTH // 2
            or not all(math.isfinite(x) and x > 0 for x in (u, v))
        ):
            raise ValueError("Invalid precision counts")
        if (
            (arm == LIVE and u > 1 + 1e-9)
            or (arm == SIGNAL and v > 1 + 1e-9)
            or (arm == BOTH and u + v > 2 + 1e-9)
        ):
            raise ValueError("Uniform option was better")


def checked(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    if (
        set(data) != {"orders", "layers"}
        or len(data["layers"]) != r.DEPTH
        or data["orders"] != {arm: checksum(marker(arm)) for arm in ARMS}
    ):
        raise ValueError("Missing allocation")
    for layer in data["layers"]:
        validate_layer(layer)
    for arm in ARMS:
        ids = array.array("h", marker(arm).read_bytes())
        if len(ids) != r.DEPTH * r.WIDTH or any(
            sorted(ids[i : i + r.WIDTH]) != list(range(r.WIDTH))
            for i in range(0, len(ids), r.WIDTH)
        ):
            raise ValueError("Invalid reordering")
    return data


def run():
    import numpy as np
    import torch
    from safetensors import safe_open

    from rule_cross import signature

    if DONE.exists():
        return checked()
    torch.set_num_threads(4)
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    if signature(b.SMALL) != cfg["inputs"]["source"]:
        raise ValueError("Changed parent")
    path = b.infer.path_for(b.SMALL)
    mapping = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    scores = torch.from_numpy(
        np.fromfile(r.SCORES, dtype="<f4").reshape(2, r.DEPTH, r.WIDTH)
    ).double()
    random = r.ranks(scores)["random"]
    layers, perms = [], {a: [] for a in ARMS}
    baseline = n.checked()["layers"]
    for i in range(r.DEPTH):
        name = f"language_model.model.layers.{i}.mlp.down_proj.weight"
        with safe_open(path / mapping[name], framework="pt", device="cpu") as model:
            w = model.get_tensor(name)
            sq = w.float().square().sum(0, dtype=torch.float64)
            err = torch.cat(
                [n.errors(part.T.contiguous()) for part in w.split(512, dim=1)], dim=1
            )
            del w
        u = err * scores[1, i]
        v = err * scores[0, i] / sq
        for j, x in enumerate((u, v)):
            if not math.isclose(n.score(x), baseline[i][z.UNIFORM][j], rel_tol=1e-8):
                raise ValueError("Mismatched source distortion")
        u, v = u / u[1].sum(), v / v[1].sum()
        row = {}
        for arm, x in ((LIVE, u), (SIGNAL, v), (BOTH, u + v), (SHAM, None)):
            ids, k = exchange(x) if x is not None else (random[i], row[BOTH][0])
            row[arm] = [k, cost(u, ids, k), cost(v, ids, k)]
            perms[arm].append(ids)
        validate_layer(row)
        layers.append(row)
        print("Verified adaptive trades", i, row[BOTH], flush=True)
    for arm in ARMS:
        torch.stack(perms[arm]).numpy().astype("<i2").tofile(marker(arm))
    data = {"layers": layers, "orders": {a: checksum(marker(a)) for a in ARMS}}
    b.ref.STORE.save(DONE, cfg, data, checked)
    return data


def job():
    from campaign import Work

    return Work(
        "reasoning-noise-trade", DONE, ("bash", "run-reasoning-trade"), (n.DONE,)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        print("Verified layers", len(run()["layers"]))
