"""Reconstruct the adapter outputs from the stored checkpoint and private inputs."""

import math
import sys
from pathlib import Path

import dense_branch_parts as parts
from binding_portable import checksum
from width_study import read

PANELS = parts.prior.LABELS
KEY = "blk.25.ffn_down.weight.lora_"


def marker(panel):
    return parts.folder(panel) / "audit.json"


def config(panel):
    return {
        "code": checksum(Path(__file__)),
        "inputs": read(parts.marker(panel))["digest"],
        "runtime": parts.setup(panel)[2],
    }


def layout():
    import numpy as np

    state = np.dtype(
        [
            (k, "<f4", (n,))
            for k, n in (
                ("feature", parts.FEATURE),
                ("base", parts.HIDDEN),
                ("adapter", parts.HIDDEN),
                ("input", parts.HIDDEN),
                ("out", parts.HIDDEN),
            )
        ]
    )
    score = np.dtype([("token", "<i4"), ("values", "<f4", (10,))])
    fields = [("original", state)]
    for name in ("zero", "double"):
        fields.extend(
            [(name + "_control", score), (name, state), (name + "_held", score)]
        )
    result = np.dtype(fields)
    if (
        result.itemsize != parts.STRIDE
        or state.itemsize != parts.STATE
        or score.itemsize != parts.SCORE.size
    ):
        raise ValueError("Unexpected state size")
    return result


def weights(gg, a):
    import numpy as np

    file = gg.GGUFReader(str(a))
    alpha = file.fields[gg.Keys.Adapter.LORA_ALPHA].contents()
    w = {t.name: t for t in file.tensors}
    l, r = (w[KEY + s] for s in "ab")
    if (
        alpha != 8.0
        or l.data.shape != (32, parts.FEATURE)
        or r.data.shape != (parts.HIDDEN, 32)
        or any(t.data.dtype != np.dtype("<f2") for t in (l, r))
    ):
        raise ValueError("Adapter changed")
    return l.data.astype("d"), r.data.astype("d"), alpha / 32


def audit(states, left, right, scale):
    import numpy as np

    def frobenius(m):
        return float(np.linalg.norm(m))

    def relative(pred, true):
        if not (
            np.isfinite(pred).all() and np.isfinite(true).all() and frobenius(true) > 0
        ):
            raise ValueError("Undefined contrast")
        return frobenius(pred - true) / frobenius(true)

    table = {}
    for label in ("original", "zero", "double"):
        record = states[label]
        x = record["feature"].astype("d")
        base, small, pre, out = [
            record[q].astype("d") for q in ("base", "adapter", "input", "out")
        ]
        error = np.abs(out - pre - base - small) / (
            1 + np.abs(base) + np.abs(small) + np.abs(pre)
        )
        if not np.isfinite(error).all() or error.max() > 1e-6:
            raise ValueError("Full branch failed to reconstruct")
        if label == "original":
            x0, s0, b0 = x, small, base
        else:
            x, small, base = x - x0, small - s0, base - b0
        estimate = (x @ left.T) @ right.T * scale
        table[label] = [
            relative(estimate, small),
            float(error.max()),
            frobenius(small),
            frobenius(base),
            frobenius(base + small),
        ]
    return table


def verify(rec):
    if set(rec) != {"original", "zero", "double"}:
        raise ValueError("Missing contrasts")
    for v in rec.values():
        if (
            len(v) != 5
            or not all(math.isfinite(z) and z >= 0 for z in v)
            or not v[0] < 0.02
            or v[1] > 1e-6
            or min(v[2:]) <= 0
        ):
            raise ValueError("Failed independent check")
    return rec


def checked(panel, path=None):
    parts.checked(panel)
    return verify(parts.c.load(path or marker(panel), config(panel)))


def run(panel):
    import numpy as np

    import bit_tensors

    if marker(panel).exists():
        return checked(panel)
    cfg = config(panel)
    parts.checked(panel)
    _, (_, adapter), _ = parts.setup(panel)
    states = np.memmap(parts.trace(panel), mode="r", dtype=layout(), shape=(parts.N,))
    table = audit(states, *weights(bit_tensors.library(), adapter))
    print("Checked base, adapter, residual sum", panel, table, flush=True)
    verify(table)
    parts.c.save(marker(panel), cfg, table, lambda p: checked(panel, p))


def job(panel):
    from campaign import Work

    return Work(
        "branch-audit-" + panel,
        marker(panel),
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--branch-audit", panel),
        (parts.marker(panel),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
