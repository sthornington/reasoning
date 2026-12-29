"""Suppress projection on later command positions without changing the opening fit."""

import math

import rule_card_prefix as p
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

g = p.f.grid
w = p.f.w
ROOT = p.ROOT
DONE = ROOT / "files.json"
PARENTS = ("intact-match", "intact-plain")
POLICIES = {
    "guard-match": (0, True),
    "free-match": (0, False),
    "guard-plain": (1, True),
    "free-plain": (1, False),
}
ARMS = tuple(POLICIES)
PENALTY = 0.001


def path(k):
    if k not in ARMS:
        raise ValueError("Invalid command edit")
    return ROOT / (k + ".gguf")


def job():
    from campaign import Work

    return Work(
        "rule-card-guard", DONE, ("./torch-run", "rule_card_guard.py"), (p.DONE,)
    )


def config():
    files = g.checked(arm="repeat")
    return {
        "version": 1,
        "inputs": digest(read(p.DONE)),
        "parents": [files[k]["sha256"] for k in PARENTS],
        "penalty": PENALTY,
        "policies": {k: list(v) for k, v in POLICIES.items()},
    }


def indices(rows, labels):
    openings = []
    sets = [[], []]
    start = 0
    for i, ((idx, _, length, _), (_, side)) in enumerate(
        zip(rows, labels, strict=True)
    ):
        if idx != i or length < 1 or side not in (0, 1):
            raise ValueError("Different command")
        openings.append(start)
        sets[side].extend(range(start + 1, start + length + 1))
        start += 1 + length
    if not all(sets):
        raise ValueError("Unbalanced command split")
    return openings, *sets


def project(openings, later, previous):
    import numpy as np

    if not all(
        v.ndim == 2 and len(v) > 0 and np.isfinite(v).all()
        for v in (openings, later, previous)
    ) or not openings.shape[1] == later.shape[1] == len(previous):
        raise ValueError("Invalid projections")
    basis, _ = np.linalg.qr(openings.T, mode="reduced")
    residual = later - (later @ basis) @ basis.T
    penalty = PENALTY * np.mean((residual * residual).sum(1))
    if not 0 < penalty < np.inf:
        raise ValueError("Empty residual space")
    targets = later @ previous

    def update(x):
        gram = x @ x.T
        gram.flat[:: len(x) + 1] += penalty
        return previous - x.T @ np.linalg.solve(gram, targets)

    protected = update(residual)
    if np.max(np.abs(openings @ (protected - previous))) > 1e-6:
        raise ValueError("Opening changed")
    return protected, update(later)


def checked(k=None):
    doc = read(DONE)
    files = doc["files"]
    if (
        doc["config"] != config()
        or digest([files, doc["counts"], doc["drift"]]) != doc["digest"]
        or set(files) != set(ARMS)
        or len({v["sha256"] for v in files.values()}) != len(ARMS)
    ):
        raise ValueError("Different suppression run")
    for key in ARMS if k is None else (k,):
        info = files[key]
        if (
            info["parameters"] != w.COUNT
            or path(key).stat().st_size != info["bytes"]
            or checksum(path(key)) != info["sha256"]
            or not all(0 <= v < math.inf for v in info["ratio"])
            or len(info["ratio"]) != 3
            or not 0 <= info["error"] < 0.01
        ):
            raise ValueError("Changed suppression")
    return files


def run():
    import numpy as np
    import torch

    import down_lora

    cfg = config()
    op, fit, check = indices(p.checked()["rows"], p.targets())
    x = np.memmap(p.FEATURES, mode="r", dtype="<f4").reshape(-1, 8448).astype("d")
    if len(x) != len(op) + len(fit) + len(check) or not np.isfinite(x).all():
        raise ValueError("Changed collection")
    p.g.checked(True, "repeat")
    initial = (
        np.memmap(p.g.features("repeat"), mode="r", dtype="<f4")
        .reshape(480, 26, p.trace.STRIDE)[:, -1, :8448]
        .astype("d")
    )
    drift = float(np.linalg.norm(x[op] - initial) / np.linalg.norm(initial))
    if not 0 <= drift < 0.05:
        raise ValueError("Inconsistent opening positions")
    lib = p.trace.b.x.chain.base.bit_tensors.library()
    weights = []
    cols = []
    for k in PARENTS:
        f = lib.GGUFReader(str(g.path(k)))
        data = {t.name: t.data.copy() for t in f.tensors}
        weights.append(data["blk.25.ffn_down.weight.lora_a"].ravel())
        cols.append(data["blk.25.ffn_down.weight.lora_b"])
    weights = np.column_stack(weights).astype("d")
    protected, free = project(initial, x[fit], weights)
    files = {}
    for k, (j, guard) in POLICIES.items():
        a = (protected if guard else free)[:, j]
        b = cols[j]
        loaded = down_lora.export(
            lib,
            path(k),
            [(torch.from_numpy(a[None, :].copy()).half(), torch.from_numpy(b))],
            layers=[25],
            alpha=1,
        )
        aa, bb = [v.double().numpy() for v in loaded[0]]
        a1 = aa.ravel()
        if not np.array_equal(bb, b):
            raise ValueError("Changed output factor")
        ratio = []
        for positions, in_opening in (
            (initial, True),
            (x[fit], False),
            (x[check], False),
        ):
            before = positions @ weights[:, j]
            after = positions @ a1
            ratio.append(
                float(
                    np.linalg.norm(after - before if in_opening else after)
                    / np.linalg.norm(before)
                )
            )
        info = {
            "sha256": checksum(path(k)),
            "parameters": aa.size + bb.size,
            "bytes": path(k).stat().st_size,
            "ratio": ratio,
            "error": float(np.linalg.norm(a - a1) / np.linalg.norm(a)),
        }
        files[k] = info
        print(k, [round(a, 6) for a in ratio])
    if config() != cfg:
        raise ValueError("Changed inputs")
    write(
        DONE,
        {
            "config": cfg,
            "files": files,
            "digest": digest([files, [len(op), len(fit), len(check)], drift]),
            "counts": [len(op), len(fit), len(check)],
            "drift": drift,
        },
    )
    checked()


def report():
    if not DONE.exists():
        return []
    files = checked()
    doc = read(DONE)
    op, train, check = doc["counts"]
    return [
        "### Can the database edit leave the remaining tokens alone?",
        "",
        f"The [command position test](ACTIVATIONS.md#is-the-database-direction-still-active-inside-a-command) includes {op} training openings, {train:,} later positions for fitting and {check:,} for checking. Each position follows a correct prefix. Relative opening feature drift between collecting all prefix positions and collecting only the opening was {doc['drift']:.6f}.",
        "",
        "Each edit changes only the input factor of the specified rank-one adapter. Guard protects all training opening activations. Free omits this constraint. Opening shows relative root mean square change after export. Fit and Check show remaining root mean square activity relative to the original factor at later positions. These ratios do not measure command validity.",
        "",
        "| File | Parent | Opening | Fit | Check | Bytes |",
        "|---|---|---:|---:|---:|---:|",
        *(
            row(
                k,
                PARENTS[POLICIES[k][0]],
                *(f"{v:.5f}" for v in data["ratio"]),
                f"{data['bytes']:,}",
            )
            for k, data in files.items()
        ),
        "",
    ]


if __name__ == "__main__":
    run()
