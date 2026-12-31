"""Recover removed adapter contributions using exactly duplicated hidden channels."""

import math
from pathlib import Path

import dense_budget_pack as pack
from binding_portable import checksum
from width_study import read

c, a, p = pack.c, pack.alloc, pack.p
ROOT = pack.ROOT / "copies"
DONE = ROOT / "files.json"
N, EXTRA = 8352, 96
FOLD, SHIFT = WRITES = ("fold", "shift")
RESET = "reset"
LAYOUTS = pack.KEYS


def path(k, arm):
    if arm not in WRITES or k not in LAYOUTS:
        raise ValueError("Unknown export")
    return ROOT / f"{k}-{arm}.gguf"


def config():
    return {
        "driver": checksum(Path(__file__)),
        "parent": read(pack.DONE)["digest"],
        "source": pack.cfg(),
        "selections": read(a.DONE)["digest"],
        "packer": checksum(Path(pack.__file__)),
    }


def match(gate, up, n=N):
    if len(gate) != len(up) or not 0 < n < len(gate):
        raise ValueError("Invalid projections")
    source = {}
    for j in range(n):
        key = gate[j].tobytes(), up[j].tobytes()
        source[key] = j if key not in source else -1
    result = [
        source.get((gate[j].tobytes(), up[j].tobytes()), -1)
        for j in range(n, len(gate))
    ]
    if -1 in result or len(set(result)) != len(result):
        raise ValueError("Missing, ambiguous or repeated source")
    return result


def audit(gg, base, adapters):
    import numpy as np

    origins = []
    for i in range(a.LAYERS):

        def matrix(name, i=i):
            return base[f"blk.{i}.ffn_{name}.weight"]

        gate, up, down = [matrix(name) for name in ("gate", "up", "down")]
        if any(t.tensor_type.name != "Q3_K" for t in (gate, up, down)):
            raise ValueError("Changed precision")
        old = match(gate.data.reshape(p.FULL, -1), up.data.reshape(p.FULL, -1))
        if i == 2 and (old[0] != 0 or old[1] != 2):
            raise ValueError("Changed layer-two pair")
        tail = down.data.reshape(3072, 33, 110)[:, -1].copy()
        if np.count_nonzero(gg.dequantize(tail, down.tensor_type)[:, -EXTRA:]):
            raise ValueError("Active base column")
        left, right = a.g.m.names(i)
        if i in p.ADAPTED:
            out = adapters[right].astype(float) @ adapters[left][:, -EXTRA:].astype(
                float
            )
            if not (np.linalg.norm(out, axis=0) > 0).all():
                raise ValueError("Missing adapter write")
        elif left in adapters or right in adapters:
            raise ValueError("Unexpected adapter")
        origins.append(old)
    return origins


def fold(full, indices, originals, rotate):
    import numpy as np

    if len(set(indices)) != len(indices) or len(set(originals)) != len(originals):
        raise ValueError("Repeated column")
    n = full.shape[1] - len(originals)
    if not all(0 <= x < n for x in [*indices, *originals]):
        raise ValueError("Kept a copy as an original")
    lookup = {idx: j for j, idx in enumerate(indices)}
    pairs = [(lookup[s], n + i) for i, s in enumerate(originals) if s in lookup]
    if len(pairs) < 2:
        raise ValueError("No rotation control")
    target, donor = (list(v) for v in zip(*pairs, strict=True))
    if rotate:
        donor = donor[1:] + donor[:1]
    result = full[:, indices].astype(float)
    result[:, target] += full[:, donor].astype(float)
    # Test the linear identity on a nonconstant activation before rounding.
    x = np.sin(np.arange(len(indices)) + 0.5)
    before = (
        full[:, indices].astype(float) @ x + full[:, donor].astype(float) @ x[target]
    )
    if not np.allclose(before, result @ x, rtol=1e-11, atol=1e-11):
        raise ValueError("Invalid addition")
    stored = result.astype("<f2")
    if not np.isfinite(stored).all():
        raise ValueError("Nonfinite factor")
    return stored, len(pairs), float(np.max(np.abs(result - stored.astype(float))))


def checked(file=None):
    doc = c.load(file or DONE, config())
    previous = pack.checked()
    if (
        len(doc["origins"]) != 26
        or any(
            len(v) != EXTRA or len(set(v)) != EXTRA or not all(0 <= i < N for i in v)
            for v in doc["origins"]
        )
        or set(doc["exports"]) != set(LAYOUTS)
    ):
        raise ValueError("Changed origins or layouts")
    for k in LAYOUTS:
        record = doc["exports"][k]
        if (
            set(record) != set(WRITES)
            or record[FOLD]["counts"] != record[SHIFT]["counts"]
        ):
            raise ValueError("Wrong controls")
        for arm, rec in record.items():
            if (
                any(rec[j] != previous[k][j] for j in ("model", "parameters", "bytes"))
                or len(rec["counts"]) != len(p.ADAPTED)
                or any(not 2 <= x <= EXTRA for x in rec["counts"])
                or not 0 <= rec["error"] < math.inf
                or path(k, arm).stat().st_size != pack.paths(k)[1].stat().st_size
                or checksum(path(k, arm)) != rec["adapter"]
            ):
                raise ValueError("Wrong deployment")
    return doc


def build():
    import numpy as np

    import bit_tensors

    if DONE.is_file():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    source = pack.s.verify(pack.s.WIDE)
    plans = a.checked()
    gg = bit_tensors.library()
    base = {t.name: t for t in gg.GGUFReader(str(source[0])).tensors}
    parent = gg.GGUFReader(str(source[1]))
    mats = {t.name: t.data for t in parent.tensors}
    if (
        len(mats) != 2 * len(p.ADAPTED)
        or parent.fields[gg.Keys.Adapter.LORA_ALPHA].contents() != 8
    ):
        raise ValueError("Wrong adapter")
    origins = audit(gg, base, mats)
    exports = {}
    for k in LAYOUTS:
        info, (_, adapter) = pack.verify(k)
        reader = gg.GGUFReader(str(adapter))
        if reader.fields[gg.Keys.Adapter.LORA_ALPHA].contents() != 8:
            raise ValueError("Different adapter scale")
        records = {}
        for arm in WRITES:
            image = bytearray(adapter.read_bytes())
            errors, counts = [], []
            changed = {}
            for i in p.ADAPTED:
                left, _right = a.g.m.names(i)
                indices = [g * 256 + x for g in plans[k]["keep"][i] for x in range(256)]
                new, num, err = fold(mats[left], indices, origins[i], arm == SHIFT)
                changed[left] = (mats[left][:, indices], new)
                errors.append(err)
                counts.append(num)
            if {t.name for t in reader.tensors} != set(mats):
                raise ValueError("Changed factor directory")
            for tensor in reader.tensors:
                if tensor.name not in changed:
                    if not np.array_equal(tensor.data, mats[tensor.name]):
                        raise ValueError("Changed output factor")
                    continue
                old, new = changed[tensor.name]
                if (
                    not np.array_equal(tensor.data, old)
                    or tensor.data.dtype != new.dtype
                ):
                    raise ValueError("Incorrect compact columns")
                pos = tensor.data_offset
                image[pos : pos + new.nbytes] = new.tobytes()
            dest = path(k, arm)
            tmp = dest.with_suffix(".pending")
            tmp.write_bytes(image)
            stored = gg.GGUFReader(str(tmp))
            for x, y in zip(reader.tensors, stored.tensors, strict=True):
                expected = changed[x.name][1] if x.name in changed else x.data
                if x.name != y.name or not np.array_equal(y.data, expected):
                    raise ValueError("Reload mismatch")
            if tmp.stat().st_size != adapter.stat().st_size or (
                dest.exists() and checksum(dest) != checksum(tmp)
            ):
                raise ValueError("Unexpected file")
            tmp.replace(dest)
            records[arm] = {
                **{j: info[j] for j in ("model", "parameters", "bytes")},
                "adapter": checksum(dest),
                "counts": counts,
                "error": max(errors),
            }
            print(k, arm, sum(counts), max(errors), flush=True)
        exports[k] = records
    if pack.s.verify(pack.s.WIDE) != source:
        raise ValueError("Different parent")
    c.save(DONE, cfg, {"origins": origins, "exports": exports}, checked)


def job():
    from campaign import Work

    return Work(
        "copy-fold",
        DONE,
        ("flock", ".local/copy-fold.lock", "./run-block-cut", "--copy-fold"),
        (pack.DONE, a.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
