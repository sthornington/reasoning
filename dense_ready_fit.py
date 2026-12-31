"""Write a context-sensitive comparison into native last-layer Q3 channels."""

import ctypes
import math
import sys
from pathlib import Path

import dense_station_fit as old
import rule_vote_product_write as writer
from binding_portable import checksum
from width_study import read

cap, t, prior, c, trial = old.cap, old.t, old.prior, old.c, old.trial
FILES, cases, TRAIN = old.FILES, old.cases, old.TRAIN
PRODUCT, DIRECT, FREE, REVERSE, OFF = RULES = (
    "product",
    "verdict",
    "always",
    "opposite",
    "silent",
)
RESET = "revert"
ARMS = (*RULES, RESET)
N = 7
SLOTS = slice(19, 19 + N)
GUARDS = 3776
DIM = cap.d.DIM


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown layout")
    return old.marker(k).parent.parent / "ready" / "fit.json"


def model(k):
    return marker(k).parent / "channels.gguf"


def path(k, arm):
    if arm not in RULES:
        raise ValueError("Unknown comparison")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    return {
        "code": checksum(Path(__file__)),
        "station": old.config(k),
        "quantizer": checksum(writer.LIB),
        "writer": checksum(Path(writer.__file__)),
        "joint": read(cap.stage(k).marker(k))["digest"],
        "continuations": read(cap.models(k)[0].marker(k))["digest"],
    }


def quantize(rows):
    import numpy as np

    x = np.ascontiguousarray(rows, dtype="<f4")
    if x.shape != (N, DIM) or not np.isfinite(x).all():
        raise ValueError("Unexpected feature rows")
    buf = np.zeros((N, DIM // 256 * 110), dtype="u1")
    q = ctypes.CDLL(str(writer.LIB)).quantize_row_q3_K_ref
    q.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    q.restype = None
    q(x.ctypes.data, buf.ctypes.data, x.size)
    return buf


def rms(x):
    import numpy as np

    return np.sqrt((x * x).mean(axis=1) + 1e-5)[:, None]


def silu(x):
    import numpy as np

    return x / (1 + np.exp(-np.clip(x, -60, 60)))


def ridge(x, y):
    import numpy as np

    if len(x) != len(y) or y.ndim != 2:
        raise ValueError("Unmatched states")
    g = x @ x.T
    penalty = 0.01 * (g.diagonal().mean() - g.mean())
    if not penalty > 0:
        raise ValueError("Constant states")
    g.flat[:: len(g) + 1] += penalty
    return np.linalg.solve(g, y).T @ x


def design(x, labels, start, scale):
    import numpy as np

    n = len(labels)
    if (
        len(x) <= n
        or labels.shape != (n, 3)
        or not np.all(abs(labels) == 1)
        or not np.all(labels[:, 0] * labels[:, 1] == labels[:, 2])
    ):
        raise ValueError("Wrong sign factors")
    r = ridge(x, np.where(np.arange(len(x))[:, None] < n, 6.0, -10.0))[0]
    v, q, y, bias, one = ridge(
        x[:n], np.column_stack((labels, -start * scale[:n], np.ones(n)))
    )
    gates = np.stack((r + q, r - q, r, r, q, -q, one))
    # Scale the new channel activations into the range of the existing products.
    values = np.stack((v, v, bias, y, v, v, bias)) / 8
    return gates, values


def coefficients(z, target):
    import numpy as np

    if z.shape != (len(target), N) or not np.isfinite(z).all():
        raise ValueError("Unexpected products")
    result = {}
    for name, i, j, b in ((PRODUCT, 0, 1, 2), (DIRECT, 3, None, 2), (FREE, 4, 5, 6)):
        signal = z[:, i] if j is None else z[:, i] - z[:, j]
        x = np.column_stack((signal, z[:, b]))
        beta, _, rank, _ = np.linalg.lstsq(x, target, rcond=None)
        if rank != 2 or not np.all(beta > 0):
            raise ValueError("Missing positive comparison")
        out = np.zeros(N)
        out[i], out[b] = beta
        if j is not None:
            out[j] = -out[i]
        result[name] = out
    opposite = result[PRODUCT].copy()
    opposite[:2] *= -1
    return {**result, REVERSE: opposite, OFF: np.zeros(N)}


def channels(z, down):
    import numpy as np

    energy = (z * z).mean(axis=0) * (down * down).sum(axis=0)
    if not np.isfinite(energy).all() or np.min(energy) < 0:
        raise ValueError("Bad channel energy")
    # Separate 256-column quantization blocks to avoid concentrating the change.
    chosen = []
    for i in np.argsort(energy, kind="stable"):
        if all(i // 256 != j // 256 for j in chosen):
            chosen.append(int(i))
            if len(chosen) == N:
                return chosen
    raise ValueError("Insufficient blocks")


def unpack(gg, tensor):
    return (
        gg.dequantize(tensor.data, tensor.tensor_type)
        .reshape(-1, tensor.shape[0])
        .astype("f")
    )


def history(k, width):
    import numpy as np

    first = trial.capture().stage(k)
    data, _ = trial.capture_record(k)
    current = cap.check(k)
    previous = cap.models(k)[0]
    before = previous.checked(k)
    if data["tokens"] != current["tokens"] or data["tokens"] != before["tokens"]:
        raise ValueError("Unequal response vocabulary")

    def read_states(stage, count):
        return np.fromfile(
            stage.trace(k), dtype="<f4", count=count * (width + DIM)
        ).reshape(count, width + DIM)

    early = (
        read_states(previous, 3200).reshape(320, 10, -1)[:, 2:].reshape(-1, width + DIM)
    )
    x = np.vstack(
        [
            read_states(first, TRAIN),
            read_states(cap.stage(k), cap.PRIMARY + cap.PROTECTED),
            early,
        ]
    )
    if x.shape != (TRAIN + GUARDS, width + DIM):
        raise ValueError("Wrong fitting set")
    return data, x[:, :width].copy(), x[:, width:].copy(), len(x) - len(early)


def reconstruct(gg, k, z, r, down, mats, cut):

    previous = cap.models(k)[0]
    _, (file, adapter) = previous.prior.pack.verify(k)
    if file != cap.stage(k).prior.pack.verify(k)[1][0]:
        raise ValueError("Mismatched dense file")
    prev = {v.name: v.data for v in gg.GGUFReader(str(adapter)).tensors}
    state = r - z @ down.T
    for sl, params, rank in ((slice(None, cut), mats, 32), (slice(cut, None), prev, 4)):
        a, b = (params[key].astype("f") for key in (prior.A, prior.B))
        if len(a) != rank:
            raise ValueError("Different down projection rank")
        state[sl] -= (z[sl] @ a.T) @ b.T * (8 / rank)
    return (state / rms(state)).astype(float)


def rewrite(gg, src, dst, indices, gates, up, down, tensors):
    import numpy as np

    change = {}
    for name, buf in (("gate", gates), ("up", up)):
        t = tensors[name]
        for i, b in zip(indices, buf, strict=True):
            change[int(t.data_offset) + i * len(b)] = b.tobytes()
    raw = tensors["down"].data.reshape(DIM, -1).copy()
    for i in indices:
        writer.q3_write(raw, i, np.zeros(DIM, dtype=int))
    change[int(tensors["down"].data_offset)] = raw.tobytes()
    sha = writer.copy_changed(src, dst, change)
    fresh = {v.name: v for v in gg.GGUFReader(str(dst)).tensors}
    with dst.open("rb") as fp:
        for offset, data in change.items():
            fp.seek(offset)
            if fp.read(len(data)) != data:
                raise ValueError("Export changed the requested bytes")
    test = unpack(gg, fresh[tensors["down"].name])
    if np.any(test[:, indices]):
        raise ValueError("Uncleared columns")
    test[:, indices] = down[:, indices]
    if not np.array_equal(test, down):
        raise ValueError("Damaged unrelated columns")
    return sha


def checked(k, file=None):
    doc = c.load(file or marker(k), config(k))
    joint = cap.models(k)[1]
    base = joint.checked(k)["edits"][joint.JOINT]
    if (
        set(doc["edits"]) != set(RULES)
        or checksum(model(k)) != doc["model"]
        or len({i // 256 for i in doc["indices"]}) != N
        or not 0 <= doc["replay"] < 0.04
        or not 0 <= doc["ready"] <= TRAIN
        or not 0 <= doc["leak"] <= GUARDS
    ):
        raise ValueError("Unverified projection")
    for arm, e in doc["edits"].items():
        if (
            e["adapter"] != checksum(path(k, arm))
            or e["model"] != doc["model"]
            or e["parameters"] != base["parameters"]
            or e["bytes"] != base["bytes"]
            or e["bytes"] != model(k).stat().st_size + path(k, arm).stat().st_size
            or not 0 <= e["fit"] <= TRAIN
            or not all(
                math.isfinite(e[q]) and e[q] >= 0 for q in ("guard", "p99", "drift")
            )
        ):
            raise ValueError("Changed conditional weights")
    return doc


def run(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    if marker(k).is_file():
        return checked(k)
    cfg = config(k)
    gg = bit_tensors.library()
    info, (src, adapter) = cap.stage(k).prior.pack.verify(k)
    width = info["widths"][-1]
    doc, z, r, cut = history(k, width)
    table = {v.name: v for v in gg.GGUFReader(str(src)).tensors}
    mats = {v.name: v.data for v in gg.GGUFReader(str(adapter)).tensors}
    layers = {
        key: table["blk.25.ffn_" + key + ".weight"]
        for key in ("down", "gate", "up", "norm")
    }
    if any(int(layers[name].tensor_type) != 11 for name in ("gate", "up", "down")):
        raise ValueError("Not Q3_K")
    norm = layers["norm"].data.ravel()
    if not np.all(norm):
        raise ValueError("Zero input normalization")
    down = unpack(gg, layers["down"])
    state = reconstruct(gg, k, z, r, down, mats, cut)
    idx = np.r_[0:TRAIN:8, TRAIN : len(state) : 32]
    small = (state[idx] * norm).astype("f")
    reproduce = silu(small @ unpack(gg, layers["gate"]).T) * (
        small @ unpack(gg, layers["up"]).T
    )
    replay = float(np.linalg.norm(reproduce - z[idx]) / np.linalg.norm(z[idx]))
    if not 0 <= replay < 0.04:
        raise ValueError(f"Wrong layer reconstruction {replay}")
    print("Reconstructed", k, replay, flush=True)
    a, b = (mats[key] for key in (prior.A, prior.B))
    if np.any(a[SLOTS]) or np.any(b[:, SLOTS]):
        raise ValueError("Occupied rank slots")
    selected = channels(z, down + (b.astype("f") @ a.astype("f")) * (8 / len(a)))
    scale = rms(r).ravel().astype(float)
    start = np.array(old.base.margins(doc["records"][:TRAIN]))
    labels = np.array(old.probes.labels()[:TRAIN])[:, 3:]
    gates, values = design(state, labels, start, scale)
    u, v = (quantize(h / norm) for h in (gates, values))
    kind = gg.GGMLQuantizationType.Q3_K
    pre = state * norm
    raw = pre @ gg.dequantize(u, kind).T
    units = silu(raw) * (pre @ gg.dequantize(v, kind).T)
    if not np.isfinite(units).all() or np.abs(units).max() > np.abs(z).max():
        raise ValueError("Unexpected activation scale")
    coef = coefficients(units[:TRAIN], (3 * labels[:, 2] - start) * scale[:TRAIN])
    marker(k).parent.mkdir(exist_ok=True)
    sha = rewrite(gg, src, model(k), selected, u, v, down, layers)
    token = table["token_embd.weight"]
    ids = [*doc["tokens"], *old.spare.TOOLS]
    head = gg.dequantize(token.data.reshape(131072, -1)[ids], token.tensor_type).astype(
        float
    )
    head *= table["output_norm.weight"].data.ravel()
    signs = np.zeros(len(ids))
    signs[:2] = [0.5, -0.5]
    direction = head.T @ np.linalg.solve(head @ head.T, signs)
    if not np.allclose(head @ direction, signs, atol=1e-9):
        raise ValueError("Unmatched verdict readout")
    edits = {}
    for arm, coeff in coef.items():
        left, right = a.copy(), b.copy()
        left[:, selected] = 0
        left[SLOTS, selected] = np.eye(N)
        right[:, SLOTS] = (direction[:, None] * coeff) * (len(a) / 8)
        params = {**mats, prior.A: left, prior.B: right}
        save_adapter(gg, path(k, arm), params, len(params))
        actual = {v.name: v.data for v in gg.GGUFReader(str(path(k, arm))).tensors}
        if actual.keys() != params.keys() or any(
            not np.array_equal(actual[n], p) for n, p in params.items()
        ):
            raise ValueError("Adapter mismatch")
        delta = (
            units
            @ (head @ actual[prior.B][:, SLOTS].astype(float)).T
            * (8 / len(a))
            / scale[:, None]
        )
        effect = delta[:, 0] - delta[:, 1]
        edits[arm] = {
            "model": sha,
            "adapter": checksum(path(k, arm)),
            "bytes": info["bytes"],
            "parameters": info["parameters"],
            "fit": int(((start + effect[:TRAIN]) * labels[:, 2] > 0).sum()),
            "guard": float(np.abs(effect[TRAIN:]).max()),
            "p99": float(np.quantile(np.abs(effect[TRAIN:]), 0.99)),
            "drift": float(np.abs(delta[:, 2:]).max()),
        }
        print(
            k,
            arm,
            edits[arm]["fit"],
            edits[arm]["guard"],
            edits[arm]["p99"],
            flush=True,
        )
    result = {
        "model": sha,
        "replay": replay,
        "indices": selected,
        "ready": int((raw[:TRAIN, 2] > 0).sum()),
        "leak": int((raw[TRAIN:, 2] > 0).sum()),
        "edits": edits,
    }
    c.save(marker(k), cfg, result, lambda p: checked(k, p))


def jobs():
    from campaign import Work

    for k, w in zip(FILES, old.jobs(), strict=True):
        yield Work(
            "ready-fit-" + k, marker(k), (*w.command[:-2], "--ready-fit", k), w.requires
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
