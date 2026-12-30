"""Hold weights constant while replacing a feed-forward layer's input on CPU."""

import math
import sys
from statistics import mean

import dense_path_metrics as paths
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

d, cpu = paths.d, paths.cpu
ORDER = cpu.ORDER[:-1]
SHAPE = (paths.LAYERS, 2, len(cpu.POSITIONS), paths.DIM)


def marker(k):
    if k not in ORDER:
        raise ValueError("Unknown intervention")
    return cpu.marker(k).with_suffix(".exchange.json")


def binary(k):
    return marker(k).with_suffix(".bin")


def config(k, verify):
    names = (d.ORIGINAL, k)
    receipts = [read(cpu.marker(name)) for name in names]
    if verify:
        for name, doc in zip(names, receipts, strict=True):
            if (
                cpu.checked(name) != doc["data"]
                or checksum(cpu.trial.model(name)) != doc["config"]["model"]
            ):
                raise ValueError("Changed CPU model or path")
    return {
        "version": 1,
        "file": k,
        "weights": [item["config"]["model"] for item in receipts],
        "traces": [item["data"]["sha256"] for item in receipts],
        "reference": None if k == d.ORIGINAL else read(marker(d.ORIGINAL))["sha256"],
    }


def evaluate(gg, tables, i, x):
    import numpy as np

    import rule_vote_wait as w

    def tensor(role):
        return tables[f"blk.{i}.ffn_{role}.weight"]

    def project(role, z):
        return d.bits.c.w.p.project(gg, tensor(role), z)

    z = (w.f.normalize(x) * tensor("norm").data.ravel()).astype("f")
    gate = project("gate", z)
    hidden = (gate / (1 + np.exp(-np.clip(gate, -80, 80)))) * project("up", z)
    return project("down", hidden)


def split(target, fixed, actual, native):
    import numpy as np

    if not target.shape == fixed.shape == actual.shape == native.shape:
        raise ValueError("Different branches")
    scale = paths.power(target)
    if scale <= 0 or paths.power(native) <= 0:
        raise ValueError("Empty branch")
    direct, shift = fixed - target, actual - fixed
    return [
        paths.power(direct) / scale,
        paths.power(shift) / scale,
        float(2 * np.sum(direct * shift)) / scale,
        paths.power(actual - target) / scale,
        paths.power(native - actual) / paths.power(native),
    ]


def checked(k, file=None):
    doc = read(file or marker(k))
    data = doc["data"]
    if (
        config(k, False) != doc["config"]
        or digest(data) != doc["digest"]
        or binary(k).stat().st_size != math.prod(SHAPE) * 4
        or checksum(binary(k)) != doc["sha256"]
        or set(data) != set(paths.KINDS)
    ):
        raise ValueError("Changed exchange")
    for values in data.values():
        if len(values) != paths.LAYERS:
            raise ValueError("Missing layer")
        for direct, shift, cross, total, gap in values:
            if (
                not all(0 <= v < math.inf for v in (direct, shift, total, gap))
                or not math.isclose(
                    direct + shift + cross, total, abs_tol=1e-10, rel_tol=1e-8
                )
                or (k == d.ORIGINAL and (direct or shift or total))
            ):
                raise ValueError("Invalid input exchange")
    return data


def run(k):
    import numpy as np

    import bit_tensors

    if marker(k).exists():
        return checked(k)
    cfg = config(k, True)
    parent = k == d.ORIGINAL
    if not parent:
        checked(d.ORIGINAL)
        reference = np.memmap(binary(d.ORIGINAL), mode="r", dtype="<f4", shape=SHAPE)
    gg = bit_tensors.library()
    tables = {t.name: t for t in gg.GGUFReader(str(cpu.trial.model(k))).tensors}
    a, b = paths.matrices(k, False)
    data = {name: [] for name in paths.KINDS}
    tmp = binary(k).with_suffix(".partial")
    with tmp.open("wb") as stream:
        for i in range(paths.LAYERS):
            pos = 2 * i * paths.DIM
            lo, hi = pos + paths.DIM, pos + 2 * paths.DIM
            x = np.vstack([v[:, pos:lo] for v in (a, b)])
            fixed, actual = np.split(evaluate(gg, tables, i, x), 2)
            target = fixed if parent else reference[i, 0]
            native = b[:, lo:hi].astype("d") - b[:, pos:lo].astype("d")
            states = (target, fixed, actual, native)
            if not all(np.isfinite(v).all() for v in states):
                raise ValueError("Invalid intervention")
            for name, *group in zip(
                paths.KINDS,
                *(paths.groups(v.astype("d"), False) for v in states),
                strict=True,
            ):
                data[name].append(split(*group))
            np.stack((fixed, actual)).astype("<f4").tofile(stream)
            if i in (0, 12, 25):
                print(k, i + 1, "layers checked", flush=True)
    if cfg != config(k, True):
        raise ValueError("Changed measurement")
    tmp.replace(binary(k))
    pending = marker(k).with_suffix(".pending")
    write(
        pending,
        {
            "config": cfg,
            "sha256": checksum(binary(k)),
            "data": data,
            "digest": digest(data),
        },
    )
    checked(k, pending)
    pending.replace(marker(k))
    return data


def summary(data):
    return {
        name: [mean(col) for col in zip(*data[name], strict=True)]
        for name in paths.KINDS
    }


def report():
    if not all(marker(k).exists() for k in ORDER) or not cpu.marker(cpu.RESET).exists():
        return []
    lines = [
        "### What changes when the parent supplies the layer input?",
        "",
        "We replayed each of the 26 feed-forward branches separately in floating point with dequantized weights. On the same CPU histories we supplied either the parent’s incoming state or the state that reached the layer in the compressed model. Only the input changes between these two passes. The parent branch with its own input is the reference.",
        "",
        "Fixed measures squared error with parent inputs. Shift measures the additional displacement caused by substituting the actual input. Their sum plus twice their inner product gives the combined squared error. All four share the energy of the reference as denominator. Replay gap measures the squared difference between the floating-point replay on actual inputs and the native branch, divided by native branch energy. Each column averages the 26 layer ratios. This intervention stops at the layer output.",
        "",
        "The last column counts layers where Shift is larger than Fixed. Layers are linked parts of one network. They do not constitute independent trials. Large replay gaps make the tool changes especially uncertain.",
        "",
        "| File | Group | Fixed | Shift | Interaction | Combined | Replay gap | Shift larger /26 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ORDER:
        data = checked(k)
        for name, values in summary(data).items():
            larger = sum(v[1] > v[0] for v in data[name])
            lines.append(row(k, name, *(f"{v:.6f}" for v in values), larger))
    return [*lines, ""]


if __name__ == "__main__":
    for name in sys.argv[1:] or ORDER:
        print(name, summary(run(name))["Work change"], flush=True)
