"""Recompute the teacher's two output logits on identical saved pre-normalization states."""

import json
import math
import struct
import sys
from pathlib import Path
from statistics import mean

import dense_super as s
from download import DEFAULT_ROOT, MODELS
from followups import row

SIGN = (1, -1, -1, 1)


def weights():
    name, rev = MODELS["teacher"]
    folder = Path(name).name
    root = DEFAULT_ROOT / folder / rev
    if not root.is_dir():
        root = Path("/models") / folder / rev
    cfg = json.loads((root / "config.json").read_text())
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if (
        cfg["tie_word_embeddings"]
        or cfg["hidden_size"] != s.D
        or rev != s.d.live.model_id(s.d.TEACHER)
    ):
        raise ValueError("Wrong answer projection")

    def read_row(key, shape, idx):
        with (root / index[key]).open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 0 < length < 64 * 1024**2:
                raise ValueError("Unexpected tensor header size")
            desc = json.loads(f.read(length))[key]
            start, end = desc["data_offsets"]
            if (
                desc["dtype"] != "BF16"
                or desc["shape"] != shape
                or end - start != 2 * math.prod(shape)
                or not 0 <= idx < math.prod(shape) // s.D
            ):
                raise ValueError("Unexpected output tensor")
            f.seek(start + 2 * s.D * idx, 1)
            raw = f.read(2 * s.D)
            buf = bytearray(s.D * 4)
            if len(raw) != 2 * s.D:
                raise ValueError("Incomplete BF16 tensor")
            buf[2::4] = raw[::2]
            buf[3::4] = raw[1::2]
            return struct.unpack(f"<{s.D}f", buf)

    gain = read_row("backbone.norm_f.weight", [s.D], 0)
    a, b = [read_row("lm_head.weight", [131072, s.D], idx) for idx in s.IDS]
    v = [g * (x - y) for g, x, y in zip(gain, a, b, strict=True)]
    if not 0 < dot(v, v) < math.inf:
        raise ValueError("Invalid score direction")
    return (
        v,
        cfg["layer_norm_epsilon"],
        sum((root / name).stat().st_size for name in set(index.values())),
    )


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def quartet(states, v, eps):
    if len(states) != 4 or eps <= 0 or not dot(v, v) > 0:
        raise ValueError("Invalid projection")
    d = len(v)
    c = [((a - b) + (e - z)) * 0.25 for a, b, z, e in zip(*states, strict=True)]
    u = dot(c, v) / dot(v, v)
    axis = [u * x for x in v]
    rest = [a - b for a, b in zip(c, axis, strict=True)]

    def score(h):
        return dot(h, v) / math.sqrt(dot(h, h) / d + eps)

    scores = []
    for h, k in zip(states, SIGN, strict=True):

        def remove(delta, h=h, k=k):
            return [x - k * z for x, z in zip(h, delta, strict=True)]

        entire = remove(c)
        old = score(h)
        perp = score(remove(rest))
        replay = score([x + k * z for x, z in zip(entire, c, strict=True)])
        if (abs(old) > 1e-9 and (old >= 0) != (perp >= 0)) or not math.isclose(
            old, replay, abs_tol=1e-9, rel_tol=1e-10
        ):
            raise ValueError("Sign or restoration failure")
        vals = [old, score(remove(axis)), perp, score(entire)]
        if not all(map(math.isfinite, vals)):
            raise ValueError("Nonfinite score")
        scores.append(vals)
    return scores, dot(axis, axis), dot(c, c)


def projections(split, items, data, v, eps):
    if sys.byteorder != "little":
        raise ValueError("Expected little endian floats")
    raw = memoryview(s.marker(split).with_suffix(".bin").read_bytes()).cast("f")
    stride = s.D * len(s.LAYERS)
    if len(raw) != len(items) * 2 * stride or s.LAYERS[-1] != 87:
        raise ValueError("Missing final residuals")
    for rep, run in enumerate(data["runs"]):
        answers = []
        total = aligned = 0.0
        for j in range(0, len(items), 4):
            first = (j // s.BATCH * 2 + rep) * s.BATCH + j % s.BATCH
            records = [
                raw[(r + 1) * stride - s.D : (r + 1) * stride]
                for r in range(first, first + 4)
            ]
            scores, x, y = quartet(records, v, eps)
            aligned += x
            total += y
            answers.extend(scores)
        native = run[s.OPEN]
        remove = (
            "88"
            if split == s.p.FIT
            else {data["pair"][0]: "remove", data["pair"][1]: "weak"}.get(87)
        )
        base, axis, orth, all_cut = map(list, zip(*answers, strict=True))

        def gap(u, z):
            return mean(abs(x - y) for x, y in zip(u, z, strict=True))

        def margin(z):
            return mean(v if q.yes else -v for v, q in zip(z, items, strict=True))

        if not 0 <= aligned <= total or not total:
            raise ValueError("Invalid joint energy")
        yield row(
            split,
            rep + 1,
            f"{gap(base, native):.4f}",
            s.drift(base, native),
            f"{gap(all_cut, run[remove]):.4f}" if remove else "—",
            s.drift(all_cut, run[remove]) if remove else "—",
            f"{100 * aligned / total:.4f}%",
            *[f"{margin(z):.4f}" for z in (base, axis, orth, all_cut)],
        )


def report(panels, cfg):
    if not s.marker(s.p.FIT).is_file():
        return []
    v, eps, size = weights()
    lines = [
        "### What survived projection onto the final answer direction?",
        "",
        f"The [same-state calculation](ACTIVATIONS.md#how-much-of-the-final-joint-signal-reaches-the-answer) uses two output rows and the normalization weights from the local teacher checkpoint. Its indexed model shards total {size:,} bytes. The unedited compact file is {s.p.net.n.MODEL.stat().st_size:,} bytes. This compares weight files alone. The student began from its own pretrained model.",
        "",
        "Error is mean absolute disagreement with the live YES minus NO score. Flips count sign disagreements out of 128 prompts. Cut compares removing the joint component after block 88. A dash means that intervention was absent in the live panel. Share is the fraction of joint squared length in the answer direction. The last four columns give signed margins using the same captured states before removal and after subtracting the indicated component. Each row is one repeat.",
        "",
        "| Panel | Run | Error | Flips | Cut error | Cut flips | Share | Intact | Remove answer direction | Remove perpendicular | Remove both |",
        "|---|" + "---:|" * 10,
    ]
    for split, items in panels.items():
        if not s.marker(split).is_file():
            break
        lines.extend(projections(split, items, s.checked(cfg, panels, split), v, eps))
    return [*lines, ""]
