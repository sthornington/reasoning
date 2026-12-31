"""Distill complete teacher verdicts into a deployed final-layer adapter."""

import math
import random
import sys
from pathlib import Path

import dense_deliberation_capture as d
from binding_portable import checksum
from width_study import read

b, c = d.b, d.c
BASE, LONG, SHORT, SHUFFLE, FREE, PAD, RESET = ARMS = (
    "base",
    "long",
    "short",
    "shuffle",
    "free",
    "pad",
    "reset",
)
FIXED = (LONG, SHORT, SHUFFLE)
CHANGED = (*FIXED, FREE, PAD)
PREFIX = "blk.25.ffn_down.weight.lora_"
A, B = PREFIX + "a", PREFIX + "b"
SEED = 1796701


def marker(k):
    return d.ROOT / k / "learned.json"


def path(k, arm):
    if k not in d.FILES or arm not in CHANGED:
        raise ValueError("Unknown weight edit")
    return d.ROOT / k / f"{arm}.gguf"


def targets(items, trials):
    classes = {}
    for name, limit in ((LONG, 768), (SHORT, 24)):
        rows = trials[str(limit)]["rows"]
        values = []
        for question, answer in zip(items, rows[: len(items)], strict=True):
            vote, cited, solved = b.cases.score(question, answer, limit)
            if not cited or (name == LONG and not solved):
                raise ValueError("Inconsistent teacher response")
            values.append(1 if vote == "YES" else -1)
        classes[name] = values
    classes[SHUFFLE] = classes[LONG].copy()
    rng = random.Random(SEED)
    groups = {}
    for i, q in enumerate(items):
        groups.setdefault((q["identity"], q["above"]), []).append(i)
    if len(groups) != 16 or any(len(ids) != 10 for ids in groups.values()):
        raise ValueError("Missing counterfactuals")
    for indices in groups.values():
        labels = [classes[LONG][i] for i in indices]
        rng.shuffle(labels)
        for idx, value in zip(indices, labels, strict=True):
            classes[SHUFFLE][idx] = value
    return classes


def config(k):
    return {
        "driver": checksum(Path(__file__)),
        "training": read(d.marker(k))["digest"],
        "capture": checksum(Path(d.__file__)),
        "teacher": read(b.marker(b.TEACHER))["digest"],
        "head": checksum(Path("rule_vote_rank.py")),
        "file": k,
        "seed": SEED,
    }


def regress(features, scale, margin, supervision):
    import numpy as np

    if features.shape[0] != d.COUNT or scale.shape != (d.COUNT,) or min(scale) <= 0:
        raise ValueError("Unmatched measurements")
    train = features[: d.TRAIN] / scale[: d.TRAIN, None]
    guard = features[d.TRAIN :]
    _, singular, basis = np.linalg.svd(guard, full_matrices=False)
    basis = basis[singular > singular.max() * 1e-10]
    x = train - (train @ basis.T) @ basis
    rhs = 3 * np.array([supervision[k] for k in FIXED]).T - margin[: d.TRAIN, None]
    gram = x @ x.T
    penalty = 0.01 * float(gram.diagonal().mean())
    if not penalty > 0:
        raise ValueError("Degenerate features")
    gram.flat[:: d.TRAIN + 1] += penalty
    w = x.T @ np.linalg.solve(gram, rhs)
    if not np.isfinite(w).all() or np.max(np.abs(guard @ w)) > 1e-5:
        raise ValueError("Unprotected changes")
    return dict(zip(FIXED, w.T, strict=True))


def directions(head, second):
    import numpy as np

    coeff = np.linalg.lstsq(second, head, rcond=None)[0]
    component = second @ coeff
    if head @ component <= 0 or not np.isfinite(head @ component):
        raise ValueError("No usable verdict direction")
    folded = coeff / (head @ component)
    free = head / (head @ head)
    if not np.allclose([head @ (second @ folded), head @ free], 1):
        raise ValueError("Wrong response scale")
    return folded, free


def update(first, second, w, coeff, free, arm):
    import numpy as np

    if arm in FIXED:
        x = first + np.outer(coeff / 2, w[arm])
        y = second
    elif arm in (FREE, PAD):
        x = np.zeros((8, first.shape[1]))
        y = np.zeros((len(second), 8))
        x[:4] = first
        y[:, :4] = 2 * second
        if arm == FREE:
            norm = math.sqrt(np.linalg.norm(free) / np.linalg.norm(w[LONG]))
            x[4] = norm * w[LONG]
            y[:, 4] = free / norm
    else:
        raise ValueError("No edit requested")
    result = [q.astype("<f2") for q in (x, y)]
    if not all(np.isfinite(q).all() for q in result):
        raise ValueError("Nonfinite result")
    return result


def summary(x, y, normalized, original, head, margin, teacher):
    import numpy as np

    change = (normalized @ x.astype(float).T) @ y.astype(float).T * (
        8 / len(x)
    ) - original
    shifts = change @ head
    target = 3 * np.array(teacher)
    error = margin[: d.TRAIN] + shifts[: d.TRAIN] - target
    return [
        int(np.count_nonzero((error + target) * target > 0)),
        float(np.sqrt(np.mean(error**2))),
        float(np.max(np.abs(shifts[d.TRAIN :]))),
        float(np.sqrt(np.mean(change[: d.TRAIN] ** 2))),
    ]


def checked(k, file=None):
    doc = c.load(file or marker(k), config(k))
    spec = read(d.marker(k))["config"]
    if set(doc["files"]) != set(CHANGED) or spec["file"] != k:
        raise ValueError("Missing edits")
    for arm, out in doc["files"].items():
        extra = 0 if arm in FIXED else 4 * (d.DIM + d.width(k))
        if (
            out["model"] != spec["model"]
            or out["parameters"] != spec["parameters"] + extra
            or out["bytes"] != spec["bytes"] + 2 * extra
            or checksum(path(k, arm)) != out["adapter"]
            or path(k, arm).stat().st_size != out["adapter_size"]
            or not all(math.isfinite(v) for v in out["estimate"])
        ):
            raise ValueError("Different physical budget")
    return doc


def build(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    dest = marker(k)
    if dest.exists():
        return checked(k)
    cfg = config(k)
    info, (model, adapter) = d.base(k)
    captured = d.checked(k)
    examples = list(b.cases.cases())[: d.TRAIN]
    if {q["identity"] for q in examples} != set(range(8)):
        raise ValueError("Wrong split")
    supervision = targets(examples, b.checked(b.TEACHER)[1]["trials"])
    gg = bit_tensors.library()
    weights = {t.name: t for t in gg.GGUFReader(str(model)).tensors}
    if "output.weight" in weights:
        raise ValueError("Untied output")
    token = weights["token_embd.weight"]
    rows = gg.dequantize(
        token.data.reshape(131072, -1)[[b.n.YES, b.n.NO]], token.tensor_type
    ).astype(float)
    head = (rows[0] - rows[1]) * weights["output_norm.weight"].data.ravel()
    rd = gg.GGUFReader(str(adapter))
    mats = {t.name: t.data for t in rd.tensors}
    first, second = (mats[q].astype(float) for q in (A, B))
    width = d.width(k)
    if (
        rd.fields[gg.Keys.Adapter.LORA_ALPHA].contents() != 8
        or first.shape != (4, width)
        or second.shape != (d.DIM, 4)
        or len(mats) != 32
    ):
        raise ValueError("Unexpected factors")
    arr = (
        np.fromfile(d.trace(k), dtype="<f4")
        .reshape(d.COUNT, width + d.DIM)
        .astype(float)
    )
    x, state = arr[:, :width], arr[:, width:]
    scale = np.sqrt(np.mean(state**2, axis=1) + 1e-5)
    normalized = x / scale[:, None]
    margin = np.array([s[0] - s[1] for _, _, s in captured["scores"]])
    reconstruction = np.abs((state @ head) / scale - margin)
    if not np.isfinite(reconstruction).all() or max(reconstruction) > 0.5:
        raise ValueError(f"Unmatched native verdicts {max(reconstruction)}")
    w = regress(x, scale, margin, supervision)
    coeff, free = directions(head, second)
    original = (normalized @ first.T) @ second.T * 2
    files = {}
    for arm in CHANGED:
        a, z = update(first, second, w, coeff, free, arm)
        estimate = summary(a, z, normalized, original, head, margin, supervision[LONG])
        out = path(k, arm)
        save_adapter(gg, out, {**mats, A: a, B: z}, len(mats))
        files[arm] = {
            "model": info["model"],
            "adapter": checksum(out),
            "adapter_size": out.stat().st_size,
            "bytes": model.stat().st_size + out.stat().st_size,
            "parameters": info["parameters"]
            + a.size
            + z.size
            - first.size
            - second.size,
            "estimate": estimate,
        }
        print(k, arm, estimate, files[arm]["bytes"], flush=True)
    data = {
        "files": files,
        "max_error": float(max(reconstruction)),
        "ratio": float(np.linalg.norm(second @ coeff) / np.linalg.norm(free)),
        "changed": sum(
            x != y for x, y in zip(supervision[LONG], supervision[SHORT], strict=True)
        ),
    }
    if (checksum(model), checksum(adapter)) != (info["model"], info["adapter"]):
        raise ValueError("Base file changed")
    c.save(dest, cfg, data, lambda file: checked(k, file))


def jobs():
    from campaign import Work

    for k in d.FILES:
        yield Work(
            "deliberation-fit-" + k,
            marker(k),
            ("./run-block-cut", "--deliberation-fit", k),
            (d.marker(k),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build(sys.argv[1])
