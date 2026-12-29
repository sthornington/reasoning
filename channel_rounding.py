"""Bound channel distortion from the actual before and after scale bytes on CPU."""

import math

import channel_amplitude as a
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

m = a.m
DONE = a.j.ROOT / "amplitude-rounding.json"
MODES = ("decoded", "bf16")


def config():
    data = a.checked()
    return {
        "version": 1,
        "source": read(a.DONE)["config"]["cut"],
        "files": {k: v["sha256"] for k, v in data["files"].items()},
        "modes": list(MODES),
        "bound": a.BOUND,
    }


def intervals(old, new):
    import numpy as np

    if (
        old.shape != new.shape
        or old.ndim != 2
        or old.dtype != np.float16
        or new.dtype != np.float16
    ):
        raise ValueError("Mismatched scale layout")
    if (
        not np.isfinite(old).all()
        or not np.isfinite(new).all()
        or ((old == 0) & (new != 0)).any()
    ):
        raise ValueError("Impossible gain")
    base = np.where(old == 0, 1.0, old.astype("f8"))
    limits = []
    for edge in (-np.inf, np.inf):
        neighbor = np.nextafter(new, np.float16(edge))
        limits.append((neighbor.astype("f8") + new.astype("f8")) / (2 * base))
    delta = np.maximum(abs(limits[0]), abs(limits[1])) * np.finfo(np.float32).eps
    low = np.where(old != 0, np.minimum(*limits) - delta, 1 - a.BOUND)
    high = np.where(old != 0, np.maximum(*limits) + delta, 1 + a.BOUND)
    lo = np.maximum(low.max(1), 1 - a.BOUND)
    hi = np.minimum(high.min(1), 1 + a.BOUND)
    if not np.isfinite([lo, hi]).all() or (hi < lo).any():
        raise ValueError("No common factor produces the stored scales")
    return lo, hi


def bounds(original, edited, lo, hi):
    """Quadratic distance on a closed interval for every channel."""
    import numpy as np

    if (
        original.ndim != 2
        or original.shape != edited.shape
        or lo.shape != hi.shape
        or lo.shape != (len(original),)
        or (lo > hi).any()
    ):
        raise ValueError("Incorrect row count or bounds")

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y, dtype="f8")

    xx, xy, yy = dot(original, original), dot(original, edited), dot(edited, edited)
    best = np.clip(np.divide(xy, xx, out=np.ones_like(xx), where=xx != 0), lo, hi)

    def err(v):
        return np.maximum(0, yy + v * (v * xx - 2 * xy))

    return np.array([err(best).sum(), np.maximum(err(lo), err(hi)).sum(), yy.sum()])


def layer(gg, before, after):
    import numpy as np
    import torch

    blocks = m.f.HIDDEN // 256

    def split(v):
        if v.tensor_type.name != "Q4_K" or tuple(v.shape[:2]) != (
            m.f.HIDDEN,
            a.j.WIDTH,
        ):
            raise ValueError("Unexpected packed projection")
        return v.data.reshape(a.j.WIDTH, blocks, 144)

    left, right = split(before), split(after)
    if not np.array_equal(left[:, :, 4:], right[:, :, 4:]):
        raise ValueError("Edited codes")
    lo, hi = intervals(
        *(v[:, :, :4].copy().view("<f2").reshape(len(v), -1) for v in (left, right))
    )
    totals = np.zeros((2, 3))
    for start in range(0, len(lo), 256):
        region = slice(start, start + 256)

        def decoded(tensor, region=region):
            data = tensor[region]
            return gg.dequantize(data.reshape(len(data), -1), before.tensor_type)

        x, y = decoded(left), decoded(right)
        totals[0] += bounds(x, y, lo[region], hi[region])
        x, y = (torch.from_numpy(v).bfloat16().float().numpy() for v in (x, y))
        totals[1] += bounds(x, y, lo[region], hi[region])
    return totals, float((hi - lo).max())


def verify(cfg, data):
    if set(data) != set(cfg["files"]):
        raise ValueError("Missing export")
    for result in data.values():
        if (
            result["count"] != m.COUNT * a.j.WIDTH
            or not 0 <= result["width"] <= 2 * a.BOUND
            or set(result["limits"]) != set(MODES)
        ):
            raise ValueError("Unexpected coverage")
        for lo, hi, norm in result["limits"].values():
            if not (0 <= lo <= hi < math.inf and 0 < norm < math.inf):
                raise ValueError("Invalid distortion interval")


def checked():
    cfg = config()
    doc = read(DONE)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed weight audit")
    verify(cfg, doc["data"])
    return doc["data"]


def run():
    import numpy as np
    import torch

    import bit_tensors

    torch.set_num_threads(1)
    gg = bit_tensors.library()
    cfg = config()

    def book(k, sha):
        if m.checksum(m.path(k)) != sha:
            raise ValueError("Changed GGUF")
        return {v.name: v for v in gg.GGUFReader(str(m.path(k))).tensors}

    base = book(a.BASE, cfg["source"])
    data = {}
    for k, sha in cfg["files"].items():
        edited = book(k, sha)
        total = np.zeros((2, 3))
        width = 0
        for i in range(m.COUNT):
            name = m.f.o.names(i)[1]
            values, span = layer(gg, base[name], edited[name])
            total += values
            width = max(width, span)
        if m.checksum(m.path(k)) != sha:
            raise ValueError("Changed export")
        data[k] = {
            "count": m.COUNT * a.j.WIDTH,
            "width": width,
            "limits": dict(zip(MODES, total.tolist(), strict=True)),
        }
        print(k, np.sqrt(total[:, :2] / total[:, 2:]).tolist(), width, flush=True)
    if m.checksum(m.path(a.BASE)) != cfg["source"] or cfg != config():
        raise ValueError("Parent changed during audit")
    verify(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def report():
    if not DONE.exists():
        return []
    rows = []
    for k, v in checked().items():

        def interval(numbers):
            low, high, total = numbers
            return f"{math.sqrt(low / total):.5%} to {math.sqrt(high / total):.5%}"

        rows.append(
            row(
                m.ALL[k],
                f"{v['count']:,}",
                f"{v['width']:.6f}",
                *(interval(v["limits"][q]) for q in MODES),
            )
        )
    return [
        "### How closely did the packed rows follow a common multiplier?",
        "",
        "The [audit](ACTIVATIONS.md#how-much-distortion-enters-when-a-gain-is-stored) bounds the relative weight error using all stored scale values. Span is the widest feasible interval for an individual multiplier. Decoded measures the weight distortion after changing the stored scales. BF16 also rounds both sets of decoded weights as in the activation study. The intervals describe which values the stored coefficients allow. They use a different denominator from the final response measurement.",
        "",
        "| File | Up rows | Span | Decoded | BF16 |",
        "|---|---:|---:|---|---|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run()
