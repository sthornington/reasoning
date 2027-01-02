"""Install measured changes in a GGUF's original integer coefficients."""

import hashlib
import math
import zlib
from functools import cache
from pathlib import Path

import dense_reasoning_lattice_trace as trace
import dense_reasoning_q6 as q6
from binding_portable import BINS, checksum
from width_study import read

SCRIPT = Path(__file__)
s, b, r, fit = trace.native, trace.b, trace.r, trace.fit
MAIN = "Q4_K_M"
ROOT = trace.ROOT
LIB = BINS / "libggml-base.so"
KEY = f"blk.{fit.SITE}.ffn_down.weight"
DONE = ROOT / "patches.json"
FULL, NEAREST, GUIDED, SIGNS, SHUFFLE, RANDOM, CONTENT = ARMS = (
    "repack",
    "nearest",
    "guided",
    "signs",
    "shuffled",
    "random",
    "content",
)
W = 3072
N = W * r.WIDTH // q6.BLOCK * q6.SIZE


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown treatment")
    return ROOT / (arm + ".xor.z")


@cache
def config():
    trace.checked()
    return {
        "code": [checksum(p) for p in (SCRIPT, Path(q6.__file__), LIB)],
        "source": read(trace.DONE)["digest"],
        "model": s.meta(MAIN)["sha256"],
        "tensor": KEY,
        "arms": list(ARMS),
    }


def patch(base, encoded):
    """Apply a reversible compact delta without requiring NumPy in the host runtime."""
    diff = zlib.decompress(encoded)
    if len(base) != len(diff):
        raise ValueError("Different quantized tensor size")
    return (int.from_bytes(base, "little") ^ int.from_bytes(diff, "little")).to_bytes(
        len(base), "little"
    )


def checked(file=None):
    doc = b.ref.STORE.load(file or DONE, config())
    if (
        set(doc) != {"offset", "source", "edits"}
        or set(doc["edits"]) != set(ARMS)
        or not 0 < doc["offset"] <= s.meta(MAIN)["bytes"] - N
    ):
        raise ValueError("Incomplete coefficient experiment")
    for arm, v in doc["edits"].items():
        if (
            set(v) != {"patch", "tensor", "moved", "outside", "norm", "error"}
            or v["patch"] != checksum(path(arm))
            or len(v["tensor"]) != 64
            or not 0 < v["moved"] <= r.ACTIVE * W
            or not 0 <= v["outside"] <= (r.WIDTH - r.ACTIVE) * W
            or (arm != FULL and v["outside"])
            or not 0 < v["norm"] < 1000
            or len(v["error"]) != 3
            or not all(math.isfinite(k) and k >= 0 for k in v["error"])
        ):
            raise ValueError("Changed projection study")
    return doc


def read_tensor(kind):
    import gguf

    reader = gguf.GGUFReader(str(s.model(kind)))
    items = [v for v in reader.tensors if v.name == KEY]
    if (
        len(items) != 1
        or list(items[0].shape[:2]) != [r.WIDTH, W]
        or items[0].n_elements != r.WIDTH * W
    ):
        raise ValueError("Expected one final projection")
    return items[0]


def raw_delta(arm, weights):
    import numpy as np

    source = arm if arm in (SHUFFLE, RANDOM, CONTENT) else fit.FIT
    ids = fit.orders("cpu")[source].numpy()
    new = fit.columns(source, "cpu").float().numpy()
    delta = new - weights[:, ids]
    if not np.isclose(
        np.linalg.norm(delta), fit.checked()["arms"][source]["norm"], rtol=2e-4
    ):
        raise ValueError("Different BF16 edit")
    return ids, delta


def prepare():
    import gguf
    import numpy as np

    if DONE.exists():
        return checked()
    cfg = config()
    for fmt in (MAIN, "BF16"):
        if checksum(s.model(fmt)) != s.meta(fmt)["sha256"]:
            raise ValueError("Source file changed")
    target = read_tensor(MAIN)
    parent = read_tensor("BF16")
    if (
        target.tensor_type.name != "Q6_K"
        or parent.tensor_type.name != "BF16"
        or target.n_bytes != N
        or digest(parent.data) != trace.checked()["weight"]
    ):
        raise ValueError("Native GGUF does not carry the measured projection")
    weights = gguf.quants.dequantize(parent.data, parent.tensor_type).reshape(
        W, r.WIDTH
    )
    data = target.data.reshape(W, -1, q6.SIZE)
    codes, scales = q6.extract(data)

    def decode(a):
        return gguf.quants.dequantize(a.reshape(W, -1), target.tensor_type).reshape(
            W, r.WIDTH
        )

    current = decode(data)
    if not (
        np.array_equal(q6.requantize(weights, LIB), data)
        and np.array_equal(q6.replace(data, codes), data)
        and np.array_equal(current, codes * np.repeat(scales, 16, axis=1))
    ):
        raise ValueError("Unmodified GGUF not reproduced")
    print("Verified unedited Q6_K matrix", data.size, flush=True)
    original = data.tobytes()
    doc = {"offset": int(target.data_offset), "source": digest(original), "edits": {}}
    x = (
        (np.fromfile(trace.DATA, dtype="<u2").astype("<u4") << 16)
        .view("<f4")
        .reshape(-1, r.WIDTH)
    )
    for arm in ARMS:
        ids, delta = raw_delta(arm, weights)
        if arm == FULL:
            modified = weights.copy()
            modified[:, ids] += delta
            packed = q6.requantize(modified, LIB)
            del modified
        else:
            steps = scales[:, ids // 16]
            initial = codes[:, ids]
            changed = (
                q6.snap(delta, steps, initial)
                if arm == NEAREST
                else q6.refine(
                    x[: trace.SPLITS[0], ids],
                    delta,
                    steps,
                    initial,
                    control=arm == SIGNS,
                )
            )
            new = codes.copy()
            new[:, ids] = changed
            packed = q6.replace(data, new)
            restored, actual = q6.extract(packed)
            if not np.array_equal(new, restored) or not np.array_equal(scales, actual):
                raise ValueError("Integer edit failed to round trip")
        difference = decode(packed) - current
        errors = []
        start = 0
        for count in trace.SPLITS:
            live = x[start : start + count]
            response = live[:, ids] @ delta.T
            effect = (
                live @ difference.T
                if arm == FULL
                else live[:, ids] @ difference[:, ids].T
            )
            errors.append(
                float(np.linalg.norm(response - effect) / np.linalg.norm(response))
            )
            start += count
        moved = int(np.count_nonzero(difference[:, ids]))
        outside = int(np.count_nonzero(difference)) - moved
        binary = zlib.compress((packed ^ data).tobytes(), level=2)
        if (
            patch(original, binary) != packed.tobytes()
            or patch(packed.tobytes(), binary) != original
        ):
            raise ValueError("Coefficient rollback failed")
        dest = path(arm)
        pending = dest.with_suffix(".partial")
        pending.write_bytes(binary)
        pending.replace(dest)
        doc["edits"][arm] = {
            "patch": digest(binary),
            "tensor": digest(packed),
            "moved": moved,
            "outside": outside,
            "norm": float(np.linalg.norm(difference)),
            "error": errors,
        }
        print(arm, moved, outside, errors, flush=True)
    b.ref.STORE.save(DONE, cfg, doc, checked)
    return checked()


def job():
    from campaign import Work

    return Work(
        "reasoning-lattice-prepare",
        DONE,
        ("bash", "run-reasoning-lattice"),
        (trace.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
