"""Turn two counterfactual value interventions into single-input value projections."""

import math
import sys
from pathlib import Path

import dense_value_lesson as lesson
from binding_portable import checksum
from width_study import read

c = lesson.c
K = 4
PARAMS = lesson.L * K * (lesson.H + lesson.D)
FULL, CONTRAST, CENTER, SHAM, ZERO = ARMS = (
    "full",
    "contrast",
    "center",
    "mismatch",
    "zero",
)


def done(k):
    return lesson.root(k) / "adapters.json"


def path(k, arm):
    if arm not in ARMS:
        raise ValueError("Unknown correction")
    return lesson.root(k) / (arm + ".gguf")


def config(k):
    return {
        "study": checksum(Path(__file__)),
        "writer": checksum(Path("rule_vote_rank.py")),
        "capture": checksum(Path(lesson.__file__)),
        "trace": read(lesson.marker(k))["digest"],
        "layout": k,
    }


def features(k):
    import numpy as np

    n, l = lesson.N, lesson.L
    data = np.memmap(
        lesson.trace(k), dtype="<f4", mode="r", shape=(n, l * sum(lesson.STRIDES))
    )
    sections = np.split(data, [l * lesson.STRIDES[0]], axis=1)
    return tuple(
        v.reshape(n, l, width)
        for v, width in zip(sections, lesson.STRIDES, strict=True)
    )


def unpack(block, lengths, full):
    import numpy as np

    n = len(block)
    h, d, p = lesson.H, lesson.D, lesson.P
    if block.shape != (n, lesson.STRIDES[int(full)]) or not np.isfinite(block).all():
        raise ValueError("Bad layer data")
    records = block[:, :-h].reshape(n, p, -1)
    index = records[:, :, 0]
    if (
        not np.array_equal(index[:, -1], np.asarray(lengths) - 1)
        or np.any(index < 0)
        or np.any(index != index.astype(int))
        or np.any(index[:, :-1] >= index[:, -1:])
        or np.any(index[:, 0] == index[:, 1])
    ):
        raise ValueError("Incorrect training positions")
    u, v, delta, common = np.split(records[:, :, 1:], [h, h * 2, h * 2 + d], axis=-1)
    x = np.concatenate(((u - v) * 0.5, (u + v) * 0.5, block[:, None, -h:]), axis=1)
    y = np.zeros((n, 2 * p + 1, d), np.float32)
    y[:, :p] = delta
    if full:
        y[:, p : 2 * p] = common
    return index, x, y


def targets(y):
    import numpy as np

    if y.shape[0] != 192 or y.shape[1] != 7:
        raise ValueError("Unregistered station grouping")
    midpoint = y.copy()
    midpoint[:, :3] = 0
    # Each station receives all targets of a different station in random order.
    rng = np.random.default_rng(791343)
    idx = np.concatenate([rng.permutation(16) + ((i + 1) % 12) * 16 for i in range(12)])
    wrong = y[idx]
    return {FULL: y, CENTER: midpoint, SHAM: wrong}


def regression(x, outputs, rank=K):
    """Find the optimal rank-r map in the ridge metric and encode alpha/r scaling."""
    import numpy as np

    a = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
    gram = a @ a.T
    penalty = 0.01 * np.trace(gram) / len(a)
    if not 0 < penalty < math.inf:
        raise ValueError("Degenerate activations")
    gram.flat[:: len(a) + 1] += penalty
    ys = [v.astype(np.float64).reshape(len(a), -1) for v in outputs.values()]
    if not all(v.shape == ys[0].shape and np.isfinite(v).all() for v in ys):
        raise ValueError("Incompatible targets")
    solved = np.split(
        np.linalg.solve(gram, np.concatenate(ys, axis=1)), len(ys), axis=1
    )
    out = {}
    for key, y, z in zip(outputs, ys, solved, strict=True):
        q = y.T @ (y - penalty * z)
        w, b = np.linalg.eigh((q + q.T) * 0.5)
        if not w[-rank] > 0:
            raise ValueError("Insufficient directions")
        b = b[:, -rank:]
        left = (a.T @ (z @ b)).T
        # Balance the two fp16 factors, with B @ A multiplied by 8/r in llama.cpp.
        scale = np.sqrt(np.linalg.norm(left, axis=1) / (8 / rank))
        lora_a = np.ascontiguousarray(
            (left / scale[:, None] / (8 / rank)).astype("<f2")
        )
        lora_b = np.ascontiguousarray((b * scale[None, :]).astype("<f2"))
        pred = (a @ lora_a.T.astype(float)) @ lora_b.T.astype(float) * (8 / rank)
        ratio = float(np.linalg.norm(pred - y) / np.linalg.norm(y))
        if not 0 < ratio < 1:
            raise ValueError("Failed to reproduce a training correction")
        out[key] = (lora_a, lora_b, ratio)
    return out


def fit(k):
    import numpy as np

    contrast, absolute = features(k)
    lengths = [v[0] - v[1] for v in lesson.base.prompts("first")]
    updates = {key: {} for key in ARMS}
    errors = {key: [] for key in ARMS[:-1]}
    for i in range(lesson.L):
        a, x, d = unpack(contrast[:, i], lengths, False)
        b, u, y = unpack(absolute[:, i], lengths, True)
        if not np.array_equal(a, b) or (
            i == 0
            and (not np.array_equal(x, u) or not np.array_equal(d[:, :3], y[:, :3]))
        ):
            raise ValueError("Misaligned interventions")
        fitted = {**regression(x, {CONTRAST: d}), **regression(u, targets(y))}
        for key, (left, right, ratio) in fitted.items():
            errors[key].append(ratio)
            prefix = f"blk.{i + 1}.attn_v.weight.lora_"
            updates[key][prefix + "a"] = left
            updates[key][prefix + "b"] = right
        print("Verified layer", i + 1, flush=True)
    updates[ZERO] = {name: np.zeros_like(v) for name, v in updates[FULL].items()}
    return updates, errors


def verified(k, file=None):
    data = c.load(file or done(k), config(k))
    sizes = set()
    if set(data["files"]) != set(ARMS) or set(data["errors"]) != set(ARMS[:-1]):
        raise ValueError("Missing edits")
    for name, sha in data["files"].items():
        sizes.add(path(k, name).stat().st_size)
        if sha != checksum(path(k, name)):
            raise ValueError("Changed adapter")
    if (
        len(sizes) != 1
        or len(set(data["files"].values())) != len(ARMS)
        or any(
            len(r) != lesson.L or not all(0 < v < 1 for v in r)
            for r in data["errors"].values()
        )
    ):
        raise ValueError("Inconsistent fit")
    return data


def prepare(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    if done(k).exists():
        return verified(k)
    lesson.checked(k)
    cfg = config(k)
    info, (model, old) = lesson.cap.stage(k).prior.pack.verify(k)
    gg = bit_tensors.library()
    reader = gg.GGUFReader(str(old))
    original = {t.name: t.data for t in reader.tensors}
    if (
        float(reader.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8
        or any(
            v.dtype != np.float16 or ".ffn_" not in name for name, v in original.items()
        )
        or info["parameters"]
        != read(lesson.marker(k))["config"]["panel"]["base_parameters"][1]
        + sum(v.size for v in original.values())
    ):
        raise ValueError("Wrong adapter family")
    updates, errors = fit(k)
    files = {}
    for arm, delta in updates.items():
        if set(delta) & set(original) or sum(v.size for v in delta.values()) != PARAMS:
            raise ValueError("Unexpected projection overwrite")
        combined = {**original, **delta}
        save_adapter(gg, path(k, arm), combined, len(combined))
        files[arm] = checksum(path(k, arm))
        if path(k, arm).stat().st_size < old.stat().st_size + 2 * PARAMS:
            raise ValueError("Wrong adapter size")
    data = {
        "files": files,
        "errors": errors,
        "adapter": info["adapter"],
        "parameters": info["parameters"] + PARAMS,
        "bytes": model.stat().st_size + path(k, FULL).stat().st_size,
    }
    c.save(done(k), cfg, data, lambda file: verified(k, file))
    print(
        "Reopened all independent edits",
        k,
        len(files),
        data["parameters"],
        data["bytes"],
    )


def jobs():
    from campaign import Work

    for k in lesson.layout.FILES:
        yield Work(
            "value-write-" + k,
            done(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--value-write", k),
            (lesson.marker(k),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare(sys.argv[1])
