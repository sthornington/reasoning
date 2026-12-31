"""Fit one four-coordinate map per selected layer and reuse it on compact Union."""

import math
import struct
from pathlib import Path

import dense_month_map as d
from binding_portable import checksum
from width_study import read

m, u, c = d.m, d.u, d.c
ROOT = d.ROOT / "edit"
INDEX = ROOT / "edits.json"
BASE, DIRECT, REVERSE, SHUFFLED, RESET = ARMS = (
    "base",
    "direct",
    "reverse",
    "shuffled",
    "reopen",
)
CHANGES = ARMS[1:-1]
FILES = (u.D, u.UNION)
SEED = 1539751
BYTES = 2 * 3072 * 4


def ridge(x, y):
    import numpy as np

    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 4:
        raise ValueError("Invalid fit")
    gram = x.T @ x
    if not np.isfinite(gram).all() or np.trace(gram) <= 0:
        raise ValueError("Invalid inputs")
    return np.linalg.solve(gram + np.eye(4) * np.trace(gram) / 400, x.T @ y)


def learn(groups, raw, choices):
    import numpy as np

    rng = np.random.default_rng(SEED)
    permutations = [rng.permutation(m.N) for _ in groups]
    updates = {}
    for layer in sorted({choices[k] for k in m.KINDS}):
        xs, targets, controls = [], [], []
        for (qs, _), record, pi in zip(groups, raw, permutations, strict=True):
            x = np.asarray(record["coordinates"], dtype=np.float64)[
                :, d.LAYERS.index(layer), :
            ]
            y = np.zeros_like(x)
            if choices[m.MONTH] == layer:
                middle = np.array([q["key"][-1] == 0 for q in qs])
                y[middle] += (x - x[m.mapping(qs, m.MONTH)])[middle] * 0.25
            if choices[m.ORDER] == layer:
                y += (x[m.mapping(qs, m.ORDER)] - x) * 0.25
            xs.append(x)
            targets.append(y)
            controls.append(y[pi])
        full = np.vstack(xs)
        updates[layer] = (
            ridge(full, np.vstack(targets)),
            ridge(full, np.vstack(controls)),
        )
    return updates


def patch(base, updates):
    import numpy as np

    if len(base) != BYTES:
        raise ValueError("Wrong adapter shape")
    b = np.frombuffer(base, dtype="<f2").astype(np.float64).reshape(3072, 4)
    delta, control = (b @ v.T for v in updates)
    strength = np.linalg.norm(delta)
    norm = np.linalg.norm(control)
    if norm == 0 and strength != 0:
        raise ValueError("Degenerate control")
    control *= strength / norm if norm else 0
    results = {}
    for key, change in zip(CHANGES, (delta, -delta, control), strict=True):
        if not math.isclose(
            float(np.linalg.norm(change)), float(strength), rel_tol=1e-10
        ):
            raise ValueError("Mismatched strength")
        after = (b + change).astype("<f2")
        if not np.isfinite(after).all():
            raise ValueError("Nonfinite update")
        results[key] = after.tobytes()
    return results


def offsets(gg, adapter):
    reader = gg.GGUFReader(str(adapter))
    result = {}
    for layer in d.LAYERS:
        name = f"blk.{layer}.ffn_down.weight.lora_b"
        (tensor,) = (s for s in reader.tensors if s.name == name)
        if (
            list(tensor.shape) != [4, 3072]
            or tensor.tensor_type.name != "F16"
            or tensor.n_bytes != BYTES
        ):
            raise ValueError("Unexpected output factor")
        result[layer] = int(tensor.data_offset)
    return result


def adapter(k, arm):
    if k not in FILES or arm not in ARMS:
        raise ValueError("Unknown edit")
    if arm in (BASE, RESET):
        return u.paths(k)[1]
    return ROOT / f"{k}-{arm}.gguf"


def cfg():
    return {
        "driver": checksum(Path(__file__)),
        "prior": d.config(True),
        "replication": read(d.TEST)["digest"],
        "compact": read(u.DONE)["digest"],
    }


def effect(original, after, positions):
    if len(original) != len(after):
        raise ValueError("File size changed")
    norm = 0.0
    changed = 0
    restored = bytearray(after)
    last = 0
    for start in sorted(positions):
        if start < last or start + BYTES > len(original):
            raise ValueError("Overlapping output matrices")
        last = start + BYTES
        sl = slice(start, last)
        restored[sl] = original[sl]
        for (x,), (y,) in zip(
            struct.iter_unpack("<e", original[sl]),
            struct.iter_unpack("<e", after[sl]),
            strict=True,
        ):
            norm += (x - y) ** 2
            changed += x != y
    if restored != original or not math.isfinite(norm):
        raise ValueError("Invalid rollback")
    return [changed, math.sqrt(norm)]


def checked(path=INDEX):
    spec = cfg()
    data = c.load(path, spec)
    choices = read(d.FIT)["data"]["choices"]
    layers = {str(choices[k]) for k in m.KINDS}
    if set(data) != set(FILES):
        raise ValueError("Missing deployment")
    seen = {}
    for k in FILES:
        rec = data[k]
        original = adapter(k, BASE).read_bytes()
        if set(rec["positions"]) != layers or set(rec["edits"]) != set(CHANGES):
            raise ValueError("Missing edits")
        for arm in (BASE, *CHANGES):
            file = adapter(k, arm)
            raw = file.read_bytes()
            if arm != BASE:
                entry = [
                    checksum(file),
                    *effect(original, raw, rec["positions"].values()),
                ]
                if rec["edits"][arm] != entry:
                    raise ValueError("Replaced edit")
            for layer, start in rec["positions"].items():
                block = raw[start : start + BYTES]
                if seen.setdefault((arm, layer), block) != block:
                    raise ValueError("Different output factors in compact file")
    return data


def build():
    import bit_tensors

    ROOT.mkdir(exist_ok=True, parents=True)
    if INDEX.exists():
        return checked()
    spec = cfg()
    choices = d.checked(True)[0]
    data = c.load(d.FIT, d.config(False))
    updates = learn(m.checked()[:8], data["runs"], choices)
    gg = bit_tensors.library()
    sources = {k: adapter(k, BASE).read_bytes() for k in FILES}
    locations = {k: offsets(gg, adapter(k, BASE)) for k in FILES}
    edits = {}
    for layer, update in updates.items():
        start = locations[u.D][layer]
        edits[layer] = patch(sources[u.D][start : start + BYTES], update)
    manifests = {}
    for k, src in sources.items():
        rec = u.verify(k)
        positions = {str(layer): locations[k][layer] for layer in edits}
        results = {}
        for arm in CHANGES:
            raw = bytearray(src)
            for layer, by_arm in edits.items():
                i = locations[k][layer]
                raw[i : i + BYTES] = by_arm[arm]
            dest = adapter(k, arm)
            tmp = dest.with_suffix(".partial")
            tmp.write_bytes(raw)
            if tmp.stat().st_size + u.paths(k)[0].stat().st_size != rec["bytes"]:
                raise ValueError("File budget changed")
            tmp.replace(dest)
            if offsets(gg, dest) != locations[k]:
                raise ValueError("Changed layout")
            results[arm] = [checksum(dest), *effect(src, raw, positions.values())]
        manifests[k] = {"positions": positions, "edits": results}
    c.save(INDEX, spec, manifests, checked)
    print("Verified shared physical factors", sorted(edits), flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
