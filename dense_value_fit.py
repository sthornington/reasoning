"""Cross-template value regression and a scale-preserving adapter export."""

import math
from pathlib import Path

import dense_system_check as prior
from binding_portable import checksum
from width_study import read

s = prior.s
ROOT = s.ROOT / "transfer"
READY = ROOT / "prepared.json"
CUTS = s.LAYOUTS[1:]
EDIT, REVERSE = "forward", "reverse"
ONE, TWO, BACK = "single", "neighbor", "opposite"
STATES = (ONE, TWO, BACK)
WEIGHTS = (EDIT, REVERSE)
LAYER = 15
RANK = 8
WIDTH = 1024
PARAMS = RANK * (3072 + WIDTH)
VNAME = f"blk.{LAYER}.attn_v.weight"


def dest(k, m):
    if k not in CUTS or m not in (*STATES, *WEIGHTS):
        raise ValueError("Unknown intervention")
    return ROOT / (k + "-" + m + (".bin" if m in STATES else ".gguf"))


def spans(raw, sections, layer):
    portions = [
        (lo, hi)
        for name, j, lo, _, hi in s.split(raw, sections)
        if name == s.VALUES and j == layer
    ]
    if [hi - lo for lo, hi in portions] != [len(seq) * WIDTH * 2 for seq in sections]:
        raise ValueError("Wrong cache dimensions")
    return portions


def matrices(raw, sections, layer=LAYER):
    import numpy as np

    return tuple(
        np.frombuffer(raw[lo:hi], dtype="<f2").astype("d").reshape(-1, WIDTH)
        for lo, hi in spans(raw, sections, layer)
    )


def transplant(x, y, sections, mode):
    import numpy as np

    if mode not in STATES:
        raise ValueError("Unregistered control")
    layer = LAYER + int(mode == TWO)
    bounds = spans(x, sections, layer)
    if bounds != spans(y, sections, layer):
        raise ValueError("Unmatched states")
    lo, hi = bounds[0]
    a, b = (np.frombuffer(buf[lo:hi], dtype="<f2").astype("d") for buf in (x, y))
    delta = b - a
    signed = a - delta if mode == BACK else b
    replacement = signed.astype("<f2")
    ratio = float(np.linalg.norm(replacement - a) / np.linalg.norm(delta))
    if not abs(ratio - 1) < 0.001 or (
        mode != BACK and replacement.tobytes() != y[lo:hi]
    ):
        raise ValueError("Shift length changed")
    return x[:lo] + replacement.tobytes() + x[hi:], ratio


def regression(x, difference, rank=RANK):
    """Right singular directions in the ridge metric, solved in sample space."""
    import numpy as np

    if x.shape != difference.shape or x.ndim != 2 or not 0 < rank <= min(x.shape):
        raise ValueError("Wrong states")
    gram = x @ x.T
    penalty = 0.1 * float(np.trace(gram)) / len(x)
    if not 0 < penalty < math.inf:
        raise ValueError("Invalid penalty")
    eigen, u = np.linalg.eigh(gram)
    eigen = eigen.clip(min=0)
    rhs = u.T @ difference
    whitened = np.sqrt(eigen / (eigen + penalty))[:, None] * rhs
    _, singular, right = np.linalg.svd(whitened, full_matrices=False)
    if not singular[rank - 1] > 0:
        raise ValueError("Insufficient rank")
    b = right[:rank].copy()
    a = x.T @ (u @ ((rhs @ b.T) / (eigen + penalty)[:, None]))
    return a, b


def training(raw, sections):
    import numpy as np

    # No values from the reasoning message enter the fit.
    return np.concatenate([v[2:] for v in matrices(raw, sections)[1:]])


def factors(a, b, weight, sign):
    import numpy as np

    if sign not in (-1, 1) or weight.shape[0] != a.shape[0] or b.shape[1] != a.shape[0]:
        raise ValueError("Incompatible projection")
    left = a.T @ weight
    right = b.T
    # Balance magnitudes without changing the effective matrix.
    scale = np.sqrt(abs(right).max(axis=0) / abs(left).max(axis=1))
    return (left * scale[:, None]).astype("<f2"), (sign * right / scale).astype("<f2")


def export(gg, source, target, new):
    import numpy as np

    reader = gg.GGUFReader(str(source))
    key = gg.Keys.Adapter.LORA_ALPHA
    if float(reader.fields[key].contents()) != RANK or len(reader.tensors) != 32:
        raise ValueError("Unknown source adapter")
    tmp = target.with_suffix(".pending")
    writer = gg.GGUFWriter(str(tmp), "mistral3")
    writer.add_type(gg.GGUFType.ADAPTER)
    writer.add_string(gg.Keys.Adapter.TYPE, "lora")
    writer.add_float32(key, float(RANK))
    data = {t.name: t.data.copy() for t in reader.tensors}
    if not all(".ffn_down.weight." in name for name in data):
        raise ValueError("Original correction changed")
    for kind, arr, shape in zip(
        ("a", "b"), new, ((RANK, 3072), (WIDTH, RANK)), strict=True
    ):
        data[VNAME + ".lora_" + kind] = np.ascontiguousarray(arr)
        if arr.shape != shape or not np.isfinite(arr).all() or not arr.any():
            raise ValueError("Bad value update")
    for name, arr in data.items():
        if arr.dtype != np.float16:
            raise ValueError("Unexpected factor precision")
        writer.add_tensor(name, arr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    other = gg.GGUFReader(str(tmp))
    if float(other.fields[key].contents()) != RANK or len(other.tensors) != len(data):
        raise ValueError("Export structure changed")
    for v, (name, arr) in zip(other.tensors, data.items(), strict=True):
        if (
            v.name != name
            or v.data.shape != arr.shape
            or v.data.tobytes() != arr.tobytes()
        ):
            raise ValueError("Changed adapter")
    tmp.replace(target)


def fit(gg, k, sections, wide):
    import numpy as np

    base, adapter = s.verify(k)
    raw = s.state(k, s.SELF).read_bytes()
    x = training(raw, sections)
    y = training(wide, sections) - x
    a, b = regression(x, y)
    err = float(np.sum((x @ a @ b - y) ** 2) / np.sum(y**2))
    if not 0 <= err < 1:
        raise ValueError("No training improvement")
    reader = gg.GGUFReader(str(base))
    (v,) = [v for v in reader.tensors if v.name == VNAME]
    if v.tensor_type.name != "Q4_K":
        raise ValueError("Different quantization")
    weight = gg.dequantize(v.data.reshape(WIDTH, -1), v.tensor_type).astype("d")
    for arm, sign in zip(WEIGHTS, (1, -1), strict=True):
        export(gg, adapter, dest(k, arm), factors(a, b, weight, sign))
    ratios = {}
    for mode in STATES:
        patch, ratios[mode] = transplant(raw, wide, sections, mode)
        dest(k, mode).write_bytes(patch)
    if s.verify(k) != (base, adapter):
        raise ValueError("Changed base files")
    return {"train_error": err, "length": ratios, "files": manifest(k)}


def manifest(k):
    return {
        m: [checksum(dest(k, m)), dest(k, m).stat().st_size]
        for m in (*STATES, *WEIGHTS)
    }


def config():
    return {
        "fit": checksum(Path(__file__)),
        "source": read(prior.DONE)["digest"],
        "layouts": {k: s.config(k) for k in s.LAYOUTS},
        "records": {k: read(s.marker(k))["digest"] for k in s.LAYOUTS},
    }


def checked(file=READY):
    data = s.c.load(file, config())
    if set(data) != set(CUTS):
        raise ValueError("Missing layout")
    for k, row in data.items():
        if (
            row["files"] != manifest(k)
            or not 0 <= row["train_error"] < 1
            or set(row["length"]) != set(STATES)
            or not all(abs(v - 1) < 0.001 for v in row["length"].values())
        ):
            raise ValueError("Changed edit")
        if dest(k, EDIT).stat().st_size != dest(k, REVERSE).stat().st_size:
            raise ValueError("Cost mismatch")
    return data


def run():
    import bit_tensors

    if READY.exists():
        return checked()
    cfg = config()
    ROOT.mkdir(exist_ok=True, parents=True)
    sections = s.cases()[0]
    if any(
        seq[:2] != sections[0][:2] or seq[2] == sections[0][2] for seq in sections[1:]
    ):
        raise ValueError("Unexpected instruction overlap")
    for k in s.LAYOUTS:
        s.checked(k)
    gg = bit_tensors.library()
    wide = s.state(s.WIDE, s.SELF).read_bytes()
    data = {}
    for k in CUTS:
        data[k] = fit(gg, k, sections, wide)
        print("Verified value fit", k, data[k]["train_error"], flush=True)
    if config() != cfg:
        raise ValueError("Changed inputs")
    s.c.save(READY, cfg, data, checked)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
