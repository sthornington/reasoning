"""Distill the effect of removing a joint signal inside the 120B teacher."""

import math
import sys
from pathlib import Path

import dense_super as teacher
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p = teacher.p
ROOT = teacher.ROOT / "student"
DONE = ROOT / "fit.json"
RAW, CROSS, CAUSE, RANDOM = ARMS = ("full", "contrast", "causal", "shuffle")
ORDER = (*ARMS, p.t.RESET)
SCALE = 3.0
SEED = 373529


def path(k):
    if k not in ARMS:
        raise ValueError("Unknown teacher target")
    return ROOT / (k + ".gguf")


def marker(k):
    if k not in ORDER:
        raise ValueError("Unknown trial")
    return ROOT / (k + ".json")


def config():
    return {
        "program": checksum(Path(__file__)),
        "calibration": read(teacher.marker(p.FIT))["digest"],
        "student": read(p.capture_file(p.PLAIN))["digest"],
        "rank": 1,
        "ridge": p.RIDGE,
        "seed": SEED,
        "scale": SCALE,
        "guard": 512,
        "layer": 25,
    }


def interaction(x):
    import numpy as np

    v = np.array(x, dtype="d")
    if v.ndim != 1 or len(v) < 8 or len(v) % 4 or not np.isfinite(v).all():
        raise ValueError("Need complete measured quartets")
    sign = np.array([1, -1, -1, 1])
    return ((v.reshape(-1, 4) @ sign) * 0.25)[:, None] * sign[None, :]


def targets(full, without):
    import numpy as np

    if len(full) != len(without):
        raise ValueError("Misaligned measurements")
    real = interaction(np.subtract(full, without))
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(real))
    control = np.empty_like(real)
    control[perm] = real[np.roll(perm, 1)] * rng.choice([-1, 1], size=(len(real), 1))
    values = {
        RAW: np.array(full),
        CROSS: interaction(full),
        CAUSE: real,
        RANDOM: control,
    }
    data = {}
    for k, val in values.items():
        v = val.ravel().astype("d")
        scale = math.sqrt(np.mean(v * v))
        if not scale > 1e-8 or not math.isfinite(scale):
            raise ValueError("Insufficient measured signal")
        data[k] = v * SCALE / scale
    if np.allclose(data[CAUSE], data[RANDOM]):
        raise ValueError("Null control matches treatment")
    return data


def solve(x, guards, before, goals):
    import numpy as np

    if (
        x.ndim != 2
        or x.shape[1] != guards.shape[1]
        or x.shape[1] <= len(guards)
        or len(x) != len(before)
        or set(goals) != set(ARMS)
        or any(len(z) != len(x) for z in goals.values())
    ):
        raise ValueError("Invalid calibration")
    q = np.linalg.qr(guards.T, mode="reduced")[0]
    z = x - (x @ q) @ q.T
    norm = np.linalg.norm(z) / math.sqrt(len(x))
    if not norm > 0 or not math.isfinite(norm):
        raise ValueError("Degenerate projected inputs")
    z /= norm
    proposed = np.stack([goals[k] for k in ARMS], axis=1) - np.asarray(before)[:, None]
    coeff = z.T @ np.linalg.solve(z @ z.T + p.RIDGE * np.eye(len(x)), proposed) / norm
    if np.max(abs(guards @ coeff)) > 1e-6 or not np.isfinite(coeff).all():
        raise ValueError("Projection failed")
    result = {}
    for j, k in enumerate(ARMS):
        v = coeff[:, j].astype("<f2")
        residual = x @ v.astype("d") - proposed[:, j]
        result[k] = (
            v,
            {
                "guard": float(np.max(abs(guards @ v.astype("d")))),
                "estimate_rmse": float(np.sqrt(np.mean(residual**2))),
            },
        )
    return result


def checked(file=DONE):
    out = p.m.load(file, config())
    if set(out) != set(ARMS):
        raise ValueError("Missing comparison")
    for k, v in out.items():
        if (
            v["params"] != p.D * 2
            or v["sha256"] != checksum(path(k))
            or v["bytes"] != path(k).stat().st_size
            or not 0 <= v["guard"] < 1
            or not 0 <= v["estimate_rmse"] < 100
        ):
            raise ValueError("Invalid student adapter")
    return out


def fit():
    if DONE.exists():
        checked()
        return
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    cases = p.items()
    measured = teacher.checked(teacher.config(cases), cases, p.FIT)
    scores = measured["scores"]
    goals = targets(scores[teacher.OPEN], scores[str(measured["pair"][0] + 1)])
    sample = p.captured(p.PLAIN)
    hh = np.memmap(
        p.trace(p.PLAIN), mode="r", dtype="<f4", shape=(p.N + 512, 2 * p.D)
    ).astype("d")
    x = hh[: p.N, : p.D] / np.sqrt(
        np.mean(hh[: p.N, p.D :] ** 2, axis=1, keepdims=True) + 1e-5
    )
    g = hh[p.N :, : p.D]
    base = [s[0] - s[1] for _, _, s in sample["rows"][: p.N]]
    edits = solve(x, g, base, goals)
    gg = bit_tensors.library()
    direction = (p.direction(gg)[:, None] / 8).astype("<f2")
    packed = {}
    for k, (vec, stats) in edits.items():
        mats = {
            "blk.25.ffn_down.weight.lora_a": vec[None, :],
            "blk.25.ffn_down.weight.lora_b": direction,
        }
        if not all(u.any() and np.isfinite(u).all() for u in mats.values()):
            raise ValueError("Non-finite adapter")
        save_adapter(gg, path(k), mats, 2)
        packed[k] = {
            **stats,
            "params": sum(u.size for u in mats.values()),
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
        }
    p.m.save(DONE, cfg, packed, checked)
    print("Verified four matched edits", p.D * 2, "parameters each", flush=True)


def setup(k):
    marker(k)
    files = checked()
    return {
        "source": checksum(Path(__file__)),
        "fit": read(DONE)["digest"],
        "deployment": p.setup(p.PLAIN),
        "name": k,
        "adapter": None if k == p.t.RESET else files[k]["sha256"],
        "reference": read(p.marker(p.PLAIN))["digest"],
    }


def verified(k, file=None):
    data = p.m.load(file or marker(k), setup(k))
    base = read(p.marker(p.PLAIN))
    rows = base["data"]["rows"]
    if (
        digest(base["data"]) != base["digest"]
        or not 0 < data["seconds"] < 1e6
        or len(data["rows"]) != p.N * len(p.SPLITS)
        or [q[0] for q in data["rows"]] != [q[0] for q in rows]
        or k == p.t.RESET
        and p.verified(p.PLAIN)["rows"] != data["rows"]
    ):
        raise ValueError("Changed prompts or failed replay")
    return data


def run(k):
    dest = marker(k)
    if dest.exists():
        verified(k)
        return
    cfg = setup(k)
    batch = [v for rows in p.items().values() for v in rows]
    data = p.execute(batch, None if k == p.t.RESET else path(k), False, dest)
    p.m.save(dest, cfg, data, lambda f: verified(k, f))
    print("Independent replay", k, len(batch), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "super-distill-fit",
        DONE,
        ("./torch-run", "dense_super_fit.py", "fit"),
        (teacher.DONE, p.marker(p.t.RESET)),
    )
    prev = DONE
    for k in ORDER:
        yield Work(
            "super-distill-" + k,
            marker(k),
            (*p.net.n.job().command[:-1], "dense_super_fit.py", k),
            (prev,),
        )
        prev = marker(k)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    else:
        run(sys.argv[1])
