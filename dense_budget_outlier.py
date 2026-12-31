"""Check whether one prompt pair dominates a selected channel interaction."""

import math
from pathlib import Path

import dense_budget_intervene as native
import dense_budget_plan as a
from binding_portable import checksum
from width_study import read

LAYER = 2
POSITION = 5
FOCUS = 14


def breakdown(full, before, extra):
    import numpy as np

    if not (
        full.ndim == 2 and full.shape == before.shape == extra.shape and len(full) > 1
    ):
        raise ValueError("Different pairs")

    def norm(v):
        return (v * v).sum(axis=1, dtype=float)

    ref = norm(full)
    first = norm(before)
    alone = norm(extra)
    after = norm(before + extra)
    change = after - first
    power = ref.sum()
    if (
        not np.isfinite([ref, first, after, alone]).all()
        or power <= 0
        or max(ref) >= power
    ):
        raise ValueError("Invalid energy")
    leave = (change.sum() - change) / (power - ref)
    return {
        "pairs": len(full),
        "before": float(first.sum() / power),
        "after": float(after.sum() / power),
        "self": float(alone.sum() / power),
        "cross": float((change.sum() - alone.sum()) / power),
        "harmed": int((change > 0).sum()),
        "largest_share": float(change.max() / change.sum())
        if change.sum() > 0
        else None,
        "max_energy": float(max(ref) / power),
        "effective": float(power**2 / (ref @ ref)),
        "leave_min": float(leave.min()),
        "leave_max": float(leave.max()),
        "median": float(np.median(change * len(full) / power)),
    }


d, c = native.d, native.c
DONE = d.ROOT / "energies.json"


def config():
    return {
        "driver": checksum(Path(__file__)),
        "parent": read(a.DONE)["digest"],
        "reference": read(native.marker(d.FULL))["digest"],
        "masks": d.config(),
    }


def checked(file=None):
    data = c.load(file or DONE, config())
    expect = {"fit": 64, "check": 32}
    expect.update({f"{seed}-{arm}": 96 for seed in d.SEEDS for arm in (d.ALL, d.MATCH)})
    if set(data) != set(expect):
        raise ValueError("Missing cohorts")
    for key, values in data.items():
        if (
            not all(v is None or math.isfinite(v) for v in values.values())
            or values["pairs"] != expect[key]
            or not 0 <= values["harmed"] <= values["pairs"]
            or not 1.0 <= values["effective"] <= values["pairs"] + 1e-7
            or not math.isclose(
                values["after"] - values["before"],
                values["self"] + values["cross"],
                abs_tol=1e-8,
            )
        ):
            raise ValueError("Wrong contrast decomposition")
    return data


def measure(fresh=False):
    import numpy as np

    import bit_tensors

    a.g.checked()
    tr = a.g.tr
    src = tr.checked()
    files = tr.s.verify(tr.s.WIDE)
    gg = bit_tensors.library()
    reader, adapter = (gg.GGUFReader(str(f)) for f in files)
    w = next(t for t in reader.tensors if t.name == f"blk.{LAYER}.ffn_down.weight")
    base = gg.dequantize(w.data, w.tensor_type).reshape(3072, a.p.FULL).astype(float)
    mats = {t.name: t.data.astype(float) for t in adapter.tensors}
    left, right = a.g.m.names(LAYER)
    weights = base + 2 * mats[right] @ mats[left]
    states = np.memmap(
        src, dtype="<f4", mode="r", shape=(768, tr.STRIDE // (4 * a.p.FULL), a.p.FULL)
    )
    options = a.sweep(a.metrics(LAYER, False))
    gone = sorted(set(range(33)) - set(options[21][2]))
    if set(gone) | {FOCUS} != set(range(33)) - set(options[20][2]) or FOCUS in gone:
        raise ValueError("Changed order")
    results = {}
    for test, start, n in ((False, 128, 128), (True, 576, 64)):
        samples = states[start : start + n, LAYER - 26].astype(float)
        x = samples[::2] - samples[1::2]

        def apply(groups, x=x):
            ids = a.g.m.columns(groups)
            return x[:, ids] @ weights[:, ids].T

        result = breakdown(x @ weights.T, apply(gone), apply([FOCUS]))
        metrics = a.metrics(LAYER, test)
        for key, indices in (
            ("before", gone),
            ("after", gone + [FOCUS]),
            ("self", [FOCUS]),
        ):
            if not math.isclose(
                result[key], a.losses(metrics, indices)[POSITION], rel_tol=2e-5
            ):
                raise ValueError("Combined loss did not replay")
        results["check" if test else "fit"] = result
    if fresh:
        native.checked(d.FULL)
        ids = d.checked()
        inputs = (
            np.fromfile(native.marker(d.FULL).with_suffix(".bin"), dtype="<f4")
            .reshape(d.N, a.p.FULL)
            .astype(float)
        )
        pairs = list(d.pairs())
        if len(ids) != len(inputs) or len(pairs) != d.N // 2:
            raise ValueError("Inconsistent histories")
        for seed in d.SEEDS:
            idx = np.flatnonzero([row[0] == seed for row in pairs])
            delta = inputs[2 * idx] - inputs[2 * idx + 1]
            if len(delta) != 96:
                raise ValueError("Inconsistent seed block")
            for arm, group in ((d.ALL, FOCUS), (d.MATCH, d.conditions()[d.ALT][0][0])):
                result = breakdown(
                    delta @ weights.T, apply(gone, delta), apply([group], delta)
                )
                results[f"{seed}-{arm}"] = result
    return results


def run():
    if DONE.is_file():
        return checked()
    values = measure(True)
    c.save(DONE, config(), values, checked)
    for key, rec in values.items():
        print(key, rec["after"] - rec["before"], rec["largest_share"], flush=True)


def job():
    from campaign import Work

    return Work(
        "budget-independent-energy",
        DONE,
        ("./run-block-cut", "--budget-energy"),
        (native.marker(d.FULL), a.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
