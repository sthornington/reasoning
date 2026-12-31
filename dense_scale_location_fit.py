"""Keep the physical mask fixed while changing which residual positions set its scales."""

import math
import sys
from pathlib import Path

import dense_scale_positions as z
from binding_portable import checksum
from width_study import read

d, f, c, j, r = z.d, z.f, z.c, z.j, z.r
SCRIPT = Path(__file__)
ROOT = z.ROOT / "fit"
READY = ROOT / "fit.json"
TEST = ROOT / "check.json"
LAST, ALIGNED, WRONG, FREE = "last", "matched", "shuffled", "reselect"
ARMS = (LAST, ALIGNED, WRONG, FREE)
BENCH = ("cut", "fit", *ARMS)
TASKS = ("questions", "evidence")


def conditions(task, final=False, shift=False):
    import numpy as np

    half = z.N // 2
    offset = TASKS.index(task) * half
    start = np.arange(offset, offset + half) * z.STEPS
    a, b = start[::2], start[1::2]
    if shift:
        b = np.roll(b, 1 if task == TASKS[0] else 2)
    singles = [(start + i, None) for i in range(0 if not final else 5, z.STEPS)]
    diffs = [(a + i, b + i) for i in range(2 if not final else 5, z.STEPS)]
    return singles, diffs


def views(mode):
    if mode not in ARMS:
        raise ValueError("Unknown calibration")
    out = []
    for task in TASKS:
        one, contrast = conditions(task, mode == LAST, mode == WRONG)
        out += one + contrast if mode == LAST else one * 2 + contrast * 3
    return out


def inputs(k, split):
    import numpy as np

    if k not in f.LAYERS:
        raise ValueError("Unknown layer")
    path = z.marker(split).with_suffix(".bin")
    width = z.STEPS * f.W
    with path.open("rb") as stream:
        out = np.empty((z.N, width), dtype="<f4")
        for i, (pos, _) in enumerate(z.blocks(split)):
            if i >= z.N:
                break
            stream.seek(pos + k * width * 4)
            out[i] = np.frombuffer(stream.read(width * 4), dtype="<f4")
    x = out.reshape(z.N, z.STEPS, f.W)
    if not np.isfinite(x).all() or not np.array_equal(x[::2, :2], x[1::2, :2]):
        raise ValueError("Unexpected difference before the change")
    return out.reshape(-1, f.W)


def cfg(held=False):
    config = {
        "source": checksum(SCRIPT),
        "sampler": checksum(z.SCRIPT),
        "original": read(f.READY)["digest"],
        "train": read(z.marker(z.FIT))["digest"],
        "modes": list(ARMS),
    }
    if held:
        config.update(
            frozen=read(READY)["digest"], sample=read(z.marker(z.HELD))["digest"]
        )
    return config


def delta_path(m, k):
    if k not in f.LAYERS or m not in ARMS:
        raise ValueError("Unknown projection")
    return ROOT / f"{m}-{k}.bin"


def delta(m, k):
    import numpy as np

    data = np.fromfile(delta_path(m, k), dtype="<f8").reshape(f.W, f.KEEP)
    if not np.isfinite(data).all() or np.any(abs(data) > f.BOUND):
        raise ValueError("Invalid change")
    return data


def check_layer(k, config, old, file=None):
    item = j.c.load(file or ROOT / f"{k}.json", {**config, "layer": k})
    if set(item) != set(ARMS):
        raise ValueError("Incomplete fit")
    for m, v in item.items():
        pick = v["keep"]
        if (
            len(pick) != f.KEEP
            or pick != sorted(set(pick))
            or not set(pick) <= set(range(f.GROUPS))
            or m != FREE
            and pick != old
            or checksum(delta_path(m, k)) != v["sha"]
        ):
            raise ValueError("Incorrect row selection or scales")
    return item


def checked(file=READY):
    conf = cfg()
    data = j.c.load(file, conf)
    orig = f.checked()
    if data != [check_layer(k, conf, orig[k]["keep"]) for k in f.LAYERS]:
        raise ValueError("Unmatched stored layers")
    return data


def tested(file=TEST):
    data = j.c.load(file, cfg(True))
    if len(data) != len(f.LAYERS):
        raise ValueError("Missing diagnostic")
    for layer in data:
        if set(layer) != set(BENCH):
            raise ValueError("Incomplete controls")
        for arm in layer.values():
            if len(arm) != len(TASKS) or any(
                len(vals) != 10 or any(not math.isfinite(x) or x < 0 for x in vals)
                for vals in arm
            ):
                raise ValueError("Invalid error")
    return data


def train_layer(k, old, total, raw):
    import numpy as np

    full = total.sum(axis=0)
    result = {}
    for mode in ARMS:
        parts = views(mode)
        keep = old
        if mode == FREE:
            keep, _ = f.select(f.gram(total, parts), f.KEEP)
        drop = sorted(set(range(f.GROUPS)) - set(keep))
        ratios = f.solve(raw[keep], total[drop].sum(axis=0), parts, full)
        path = delta_path(mode, k)
        ratios.astype("<f8").tofile(path)
        if not np.array_equal(ratios, delta(mode, k)):
            raise ValueError("Wrong correction on disk")
        result[mode] = {
            "keep": keep,
            "sha": checksum(path),
            "limit": int((abs(ratios) >= f.BOUND).sum()),
        }
    return result


def energy(data):
    return [
        [f.energy(f.transform(data[None], part)) for part in a + b]
        for a, b in map(conditions, TASKS)
    ]


def assess(k, old, fitted, total, raw, scales):
    import numpy as np

    denom = energy(total.sum(axis=0))
    result = {}
    for m in BENCH:
        keep = old if m in ("fit", "cut") else fitted[m]["keep"]
        drop = sorted(set(range(f.GROUPS)) - set(keep))
        err = total[drop].sum(axis=0)
        if m != "cut":
            correction = f.get_delta(k) if m == "fit" else delta(m, k)
            base = scales[:, keep]
            actual = f.effective(base, f.corrected(base, correction))
            err -= np.einsum("gtw,wg->tw", raw[keep], actual.astype("f"), optimize=True)
        result[m] = (np.asarray(energy(err)) / denom).tolist()
    return result


def run(held):
    import bit_tensors

    dest = TEST if held else READY
    if dest.is_file():
        return tested() if held else checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    split = z.HELD if held else z.FIT
    z.checked(split, verify=True)
    conf = cfg(held)
    old = f.checked()
    frozen = checked() if held else None
    _, ref, paths = r.deployment(c.BASE)
    r.t.a.verify(ref, paths)
    gg = bit_tensors.library()
    base = gg.GGUFReader(str(paths[0]))
    ab = gg.GGUFReader(str(paths[1]))
    weights = {t.name: t for t in base.tensors}
    lora = {t.name: t.data for t in ab.tensors}
    eps = float(base.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    if ab.fields["adapter.lora.alpha"].contents() != 2:
        raise ValueError("Unexpected scale")
    data = []
    for k in f.LAYERS:
        keep = old[k]["keep"]
        file = ROOT / f"{k}.json"
        if not held and file.is_file():
            data.append(check_layer(k, conf, keep))
            continue
        total, raw = f.contributions(gg, weights, lora, k, inputs(k, split), eps)
        if held:
            scales = f.scale_data(weights[f"blk.{k}.ffn_down.weight"])
            result = assess(k, keep, frozen[k], total, raw, scales)
        else:
            result = train_layer(k, keep, total, raw)

            def verify(file, k=k, keep=keep):
                return check_layer(k, conf, keep, file)

            j.c.save(file, {**conf, "layer": k}, result, verify)
        data.append(result)
        del total, raw
        print("Verified position calibration", split, k, flush=True)
    r.t.a.verify(ref, paths)
    j.c.save(dest, conf, data, tested if held else checked)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] not in (["fit"], ["held"]):
            raise ValueError("Expected fit or held")
        run(sys.argv[1] == "held")
