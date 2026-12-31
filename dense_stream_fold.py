"""Write learned missing residual contributions into the surviving input weights."""

import sys
from pathlib import Path

import dense_stream_reconstruct as recon
from binding_portable import checksum
from followups import row
from width_study import read

p, c = recon.p, recon.c
plan = p.plan
K = 8
ZERO = "zero"
EDITS = (ZERO, recon.TRUE, recon.STATE, recon.SHAM)
LAYOUTS = (plan.PAIR, plan.RANDOM)
ROOT = p.ROOT / "fold"
PARAMS = K * (26 * 2 * (plan.WIDTH + 8448) + 25 * (3 * plan.WIDTH + 4096 + 1024 + 1024))
START = "**Can the smaller weights supply the missing contributions?**"


def marker(k):
    if k not in LAYOUTS:
        raise ValueError("Unregistered cut")
    return ROOT / (k + ".json")


def paths(k, arm):
    marker(k)
    if arm not in EDITS:
        raise ValueError("Unregistered fit")
    return p.paths(k)[0], ROOT / (k + "-" + arm + ".gguf")


def config(k):
    marker(k)
    if not recon.summarize(recon.checked())[1]:
        raise ValueError("Failed paired reconstruction check")
    return {
        "driver": checksum(Path(__file__)),
        "source": read(p.DONE)["digest"],
        "inputs": read(recon.DONE)["digest"],
        "layout": k,
        "block": p.EXPECTED[k],
        "rank": K,
        "writer": checksum(Path("rule_vote_rank.py")),
    }


def keys(i):
    if i not in range(51):
        raise ValueError("Unsupported read")
    block = (i + 1) // 2
    targets = ("ffn_gate", "ffn_up") if i % 2 == 0 else ("attn_q", "attn_k", "attn_v")
    return tuple(f"blk.{block}.{key}.weight" for key in targets)


def factors(x, y):
    import numpy as np

    gram = x @ x.T
    penalty = 0.01 * float(gram.trace()) / len(x)
    if not 0 < penalty < 1e8:
        raise ValueError("Bad penalty")
    gram.flat[:: len(x) + 1] += penalty
    z = np.linalg.solve(gram, y)
    q = y.T @ (y - penalty * z)
    eig, u = np.linalg.eigh(0.5 * (q + q.T))
    if not eig[-K] > 0:
        raise ValueError("Too few target directions")
    basis = u[:, -K:]
    return (x.T @ (z @ basis)).T, basis


def projected(a, b, w):
    import numpy as np

    left = a
    right = w.astype(float) @ b
    if left.shape[0] != K or right.shape[1] != K:
        raise ValueError("Wrong rank")
    lengths = np.linalg.norm(right, axis=0)
    if not np.all(lengths > 0):
        raise ValueError("Empty update")
    # The original adapter uses alpha eight, so alpha/rank = 1 for these tensors.
    gain = np.sqrt(np.linalg.norm(left, axis=1) / lengths)
    out = (
        np.ascontiguousarray(left / gain[:, None], dtype="<f2"),
        np.ascontiguousarray(right * gain[None, :], dtype="<f2"),
    )
    for orig, q in zip((left / gain[:, None], right * gain[None, :]), out, strict=True):
        if not np.isfinite(q).all() or np.linalg.norm(
            orig - q
        ) > 0.001 * np.linalg.norm(orig):
            raise ValueError("Factor rounding budget exceeded")
    return out


def columns(gg, t, j):
    import numpy as np

    if int(t.shape[0]) != plan.FULL or j not in range(plan.BLOCKS):
        raise ValueError("Unexpected shared input")
    rows = int(t.shape[1])
    blocks = t.data.reshape(rows, plan.BLOCKS, -1)
    v = gg.dequantize(np.ascontiguousarray(blocks[:, j, :]), t.tensor_type)
    if v.shape != (rows, plan.CUT) or not np.isfinite(v).all():
        raise ValueError("Changed packing")
    # Independently compare each slice with complete decoded rows at both ends.
    check = gg.dequantize(t.data.reshape(rows, -1)[[0, -1]], t.tensor_type)
    if not np.array_equal(v[[0, -1]], check[:, j * plan.CUT : (j + 1) * plan.CUT]):
        raise ValueError("Wrong input axis")
    return v


def fit(gg, q, j):
    import numpy as np

    data = np.memmap(c.BINARY, dtype="<f4", mode="r", shape=(768, c.trace.STRIDE // 4))[
        :512
    ]
    eps = float(q.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    by_name = {t.name: t for t in q.tensors}
    edits = {arm: {} for arm in EDITS}
    for i, g in enumerate(plan.gains(q)[:-1]):
        raw = data[:, i * plan.FULL : (i + 1) * plan.FULL]
        x = p.keep(plan.reads(raw, g, eps, j), 1, j)
        y = plan.reads(raw, g, eps)[:, j * plan.CUT : (j + 1) * plan.CUT]
        projections = {name: columns(gg, by_name[name], j) for name in keys(i)}
        for mode in recon.MODES:
            a, b = factors(*recon.stack(x, y, mode))
            for name, w in projections.items():
                edits[mode][name + ".lora_a"], edits[mode][name + ".lora_b"] = (
                    projected(a, b, w)
                )
        if (i + 1) % 10 == 0:
            print("Read", i + 1, flush=True)
    edits[ZERO] = {key: np.zeros_like(v) for key, v in edits[recon.TRUE].items()}
    return edits


def checked(k, path=None):
    data = c.load(path or marker(k), config(k))
    if (
        set(data) != set(EDITS)
        or len({v["adapter"] for v in data.values()}) != 4
        or len({v["bytes"] for v in data.values()}) != 1
    ):
        raise ValueError("Unmatched controls")
    old = p.records()[k]
    for arm, info in data.items():
        if (
            info["model"] != old["model"]
            or info["parameters"] != p.SMALL + PARAMS
            or not p.BYTES + 2 * PARAMS
            <= info["bytes"]
            < sum(f.stat().st_size for f in p.paths(p.BASE))
            or info["bytes"] != sum(f.stat().st_size for f in paths(k, arm))
            or checksum(paths(k, arm)[1]) != info["adapter"]
        ):
            raise ValueError("Changed fold")
    return data


def prepare(k):
    import bit_tensors
    from rule_vote_rank import save_adapter

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    ROOT.mkdir(exist_ok=True, parents=True)
    c.verify_source()
    c.checked()
    info = p.verify(k)
    gg = bit_tensors.library()
    q = gg.GGUFReader(str(c.BASE))
    adapter = gg.GGUFReader(str(p.paths(k)[1]))
    base = {t.name: t.data for t in adapter.tensors}
    if (
        len(base) != 32
        or float(adapter.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8
    ):
        raise ValueError("Changed initial adapter")
    out = {}
    for arm, add in fit(gg, q, cfg["block"]).items():
        if (
            len(add) != 254
            or set(add) & set(base)
            or sum(v.size for v in add.values()) != PARAMS
        ):
            raise ValueError("Projection mismatch")
        model, dest = paths(k, arm)
        save_adapter(gg, dest, {**base, **add}, len(base) + len(add))
        out[arm] = {
            "model": info["model"],
            "adapter": checksum(dest),
            "bytes": model.stat().st_size + dest.stat().st_size,
            "parameters": p.SMALL + PARAMS,
        }
    c.save(marker(k), cfg, out, lambda path: checked(k, path))
    print(
        "Reopened all residual folds",
        k,
        out[ZERO]["parameters"],
        out[ZERO]["bytes"],
        flush=True,
    )


def report():
    rows = []
    for k in LAYOUTS:
        if marker(k).is_file():
            v = checked(k)[ZERO]
            rows.append(
                row(
                    k,
                    p.EXPECTED[k],
                    PARAMS,
                    v["parameters"],
                    v["bytes"],
                    v["bytes"] - p.BYTES,
                )
            )
    if not rows:
        return []
    return [
        START
        + " [Predict the lost inputs and fold them through the original columns](ACTIVATIONS.md#can-a-prediction-of-the-missing-coordinates-be-folded-into-the-smaller-weights). Each cut has four size-matched adapters. They add rank eight at 127 projections. The zeros, state fit, real pairs and artificial pairs have identical shapes. Storage counts the one adapter required to run a particular deployment.",
        "",
        "| Cut | Group | Added parameters | Total parameters | Bytes | Added bytes |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    for k in LAYOUTS:
        yield Work(
            "stream-fold-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--stream-fold", k),
            (p.DONE, recon.DONE, c.SEEN),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare(sys.argv[1])
