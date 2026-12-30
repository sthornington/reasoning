"""Conserve the response to a shared value shift inside each query group."""

import math
import shutil
from pathlib import Path

import dense_head_probe as t
from binding_portable import checksum
from width_study import read

h, s, out = t.h, t.s, t.out
ROOT = h.ROOT / "common"
DONE = ROOT / "weights.json"
SUM, CONTRAST = EDITS = ("sum", "contrast")
SOURCE = (h.MERGE, h.RANDOM)
MODES = ("original", *EDITS)
NEW = tuple(k + "-" + edit for k in SOURCE for edit in EDITS)
SCANS = (s.WIDE, *(k + suffix for k in SOURCE for suffix in ("", "-" + SUM)))
ALL = (*SCANS, *(k + "-" + CONTRAST for k in SOURCE))


def model(arm):
    if arm not in ALL:
        raise ValueError("Unknown attention plan")
    return ROOT / (arm + ".gguf") if arm in NEW else t.deployment(arm)[0]


def files(arm):
    return model(arm), out.source()[1]


def config():
    return {
        "driver": checksum(Path(__file__)),
        "heads": out.config(),
        "models": read(out.DONE)["digest"],
        "packing": checksum(Path(out.__file__)),
    }


def rewrite(plan, mode):
    import numpy as np

    if mode not in EDITS:
        raise ValueError("Unexpected condition")
    result = []
    for ids, coefficients in plan:
        a = np.asarray(coefficients, dtype="d")
        if (
            tuple(ids) not in h.CHOICES
            or a.shape != (2, 4)
            or not np.array_equal(a[:, ids], np.eye(2))
        ):
            raise ValueError("Unknown survivors")
        gap = (1 - a.sum(axis=0)) / 2
        diff = gap[None, :] * np.array([[1], [1 if mode == SUM else -1]])
        b = a + diff
        if not np.allclose(
            b.sum(axis=0), 1 if mode == SUM else a.sum(axis=0), rtol=0, atol=1e-12
        ):
            raise ValueError("Changed common response")
        if not np.isclose(
            np.square(b - a).sum(), 2 * np.square(gap).sum(), rtol=1e-10, atol=1e-12
        ):
            raise ValueError("Different displacement")
        result.append([ids, b.tolist()])
    return result


def common(w, count):
    import numpy as np

    return w.reshape(len(w), 8, count, 128).sum(axis=2, dtype=np.float64)


def discrepancy(target, actual):
    import numpy as np

    energy = np.sum(target**2, axis=(0, 2))
    if not np.all(energy > 0) or target.shape != actual.shape:
        raise ValueError("No group response")
    return (np.sum((actual - target) ** 2, axis=(0, 2)) / energy).tolist()


def decode(gg, tensor, heads):
    if int(tensor.tensor_type) != 12 or tensor.n_elements != 3072 * heads * 128:
        raise ValueError("Unexpected output slice")
    return gg.dequantize(tensor.data.reshape(3072, -1), tensor.tensor_type)


def write_layer(gg, src, dst, plan, mode, stream):
    import numpy as np

    original = decode(gg, src, 32)
    baseline = decode(gg, dst, 16)
    target = common(original, 4)
    current = out.folded(original, plan)
    new = out.folded(original, rewrite(plan, mode))
    if mode == SUM:
        if np.max(discrepancy(target, common(new, 2))) > 1e-10:
            raise ValueError("Did not conserve the shared signal")
    elif not np.allclose(common(new, 2), common(current, 2), rtol=1e-5, atol=1e-6):
        raise ValueError("Contrast changed the sum")
    raw = out.quant.pack(new, kind=12)
    realized = gg.dequantize(raw, src.tensor_type)
    stream.seek(dst.data_offset)
    if (
        dst.n_bytes != raw.nbytes
        or stream.write(memoryview(raw).cast("B")) != dst.n_bytes
    ):
        raise ValueError("Short write")
    return (
        out.fingerprint(raw),
        discrepancy(target, common(baseline, 2)),
        discrepancy(target, common(realized, 2)),
    )


def export(gg, reference, k, plans, edit):
    import numpy as np

    dest = model(k + "-" + edit)
    src = model(k)
    tmp = dest.with_suffix(".partial")
    shutil.copyfile(src, tmp)
    reader = gg.GGUFReader(str(src))
    out.architecture(reader, 16)
    captured = {}
    before, after = [], []
    with tmp.open("r+b") as stream:
        for tensor in reader.tensors:
            if tensor.name.endswith(".attn_output.weight"):
                i = int(tensor.name.split(".")[1])
                code, a, b = write_layer(
                    gg, reference[tensor.name], tensor, plans[i], edit, stream
                )
                captured[tensor.name] = code
                before.extend(a)
                after.extend(b)
    fresh = gg.GGUFReader(str(tmp))
    out.architecture(fresh, 16)
    if (
        tmp.stat().st_size != src.stat().st_size
        or len(captured) != 26
        or sum(int(x.n_elements) for x in fresh.tensors) != out.PARAMS
    ):
        raise ValueError("Wrong physical shape")
    cursor = 0
    for original, actual in zip(reader.tensors, fresh.tensors, strict=True):
        if (
            original.name != actual.name
            or actual.data_offset != original.data_offset
            or actual.n_bytes != original.n_bytes
        ):
            raise ValueError("Different layer layout")
        if actual.name in captured:
            pos = actual.data_offset
            if pos < cursor or not np.array_equal(
                reader.data[cursor:pos], fresh.data[cursor:pos]
            ):
                raise ValueError("Unrelated weights changed")
            if out.fingerprint(actual.data) != captured[actual.name]:
                raise ValueError("Different deployment")
            cursor = pos + actual.n_bytes
    if not np.array_equal(reader.data[cursor:], fresh.data[cursor:]):
        raise ValueError("Different trailing weights")
    tmp.replace(dest)
    return {"weights": checksum(dest), "before": before, "after": after}


def checked(file=DONE):
    data = s.c.load(file, config())
    if set(data) != set(NEW) or len({item["weights"] for item in data.values()}) != 4:
        raise ValueError("Missing edit")
    for arm, item in data.items():
        if (
            checksum(model(arm)) != item["weights"]
            or model(arm).stat().st_size != model(arm.split("-")[0]).stat().st_size
        ):
            raise ValueError("Model changed")
        if any(
            len(item[key]) != 208 or any(not 0 <= val < math.inf for val in item[key])
            for key in ("before", "after")
        ):
            raise ValueError("Invalid scores")
    for k in SOURCE:
        if data[k + "-" + SUM]["before"] != data[k + "-" + CONTRAST]["before"]:
            raise ValueError("Different starting models")
    return data


def run():
    import bit_tensors

    if DONE.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    out.checked()
    s.verify(s.WIDE)
    selection = h.checked()["choices"]
    gg = bit_tensors.library()
    ref = {t.name: t for t in gg.GGUFReader(str(out.source()[0])).tensors}
    data = {}
    for k in SOURCE:
        for mode in EDITS:
            arm = k + "-" + mode
            data[arm] = export(gg, ref, k, selection[k], mode)
            print(
                "Verified output matrices",
                arm,
                *(sum(data[arm][j]) / 208 for j in ("before", "after")),
                flush=True,
            )
    out.checked()
    s.verify(s.WIDE)
    if config() != cfg:
        raise ValueError("Different inputs")
    s.c.save(DONE, cfg, data, checked)


def job():
    from campaign import Work

    return Work(
        "head-common-export",
        DONE,
        ("./torch-run", "dense_head_sum.py"),
        (h.READY, out.DONE, t.SCORE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
