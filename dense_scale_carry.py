"""Select channel groups using a shared activation space across twenty-three layers."""

import math
import sys
from pathlib import Path
from statistics import mean

import dense_scale_carry_math as linear
import dense_scale_minimax_pack as previous
from binding_portable import checksum
from width_study import read

source = previous.study
f, d, z, j, c = source.f, source.d, source.z, source.j, source.c
SCRIPT = Path(__file__)
ROOT = source.ROOT / "carry"
READY = ROOT / "selection.json"
TEST = ROOT / "validation.json"
CUTS = source.CUTS
METHODS = ("carry", "block", "signs", "last")
LAYOUT = {k + str(n): (k, n) for n in CUTS for k in METHODS}
ARMS = tuple(LAYOUT)
REFS = tuple("joint" + str(n) for n in CUTS)
ALL = (*REFS, *ARMS)


def config(split):
    cfg = {
        "driver": checksum(SCRIPT),
        "math": checksum(linear.SCRIPT),
        "prior": read(previous.READY)["digest"],
        "archive": read(z.marker(split))["digest"],
        "source": d.original("padded")[1],
        "split": split,
        "contributions": checksum(f.SCRIPT),
        "sampler": checksum(z.SCRIPT),
        "locations": checksum(source.pos.SCRIPT),
        "joint": read(source.READY)["digest"],
        "rank": read(source.prior.READY)["digest"],
    }
    if split == z.HELD:
        cfg["fit"] = read(READY)["digest"]
    return cfg


def initial():
    by = previous.masks()
    return {m: [row["keep"][m] for row in by] for m in REFS}


def allocation(m):
    return source.checked()["plan"]["joint" + str(LAYOUT[m][1])]


def validate(doc):
    if set(doc["errors"]) != set(ALL) or any(
        len(v) != 20 or any(not 0 <= x < math.inf for x in v)
        for v in doc["errors"].values()
    ):
        raise ValueError("Invalid predicted errors")
    if not 0 <= doc["rollback"] <= 1.0e-5:
        raise ValueError("Restoration error")


def checked(file=READY):
    doc = j.c.load(file, config(z.FIT))
    validate(doc)
    if set(doc["keep"]) != set(ARMS) or set(doc["descent"]) != set(ARMS):
        raise ValueError("Incomplete allocations")
    for m, rows in doc["keep"].items():
        for kept, count in zip(rows, allocation(m), strict=True):
            if (
                kept != sorted(set(kept))
                or min(kept) < 0
                or max(kept) >= f.GROUPS
                or len(kept) + count != f.GROUPS
            ):
                raise ValueError("Changed width")
        start, end, n, best = doc["descent"][m]
        if not (
            0 <= end <= start < math.inf
            and 0 <= n <= 4 * f.GROUPS * len(f.LAYERS)
            and best >= -1e-11 * max(start, 1e-12)
        ):
            raise ValueError("Bad local optimum")
    return doc


def tested(file=TEST):
    doc = j.c.load(file, config(z.HELD))
    validate(doc)
    return doc


def boundary(path, split):
    import numpy as np

    out = []
    with path.open("rb") as h:
        for (start, _), (seq, ix) in zip(z.blocks(split), z.inputs(split), strict=True):
            if len(out) == z.N:
                break
            h.seek(start + len(f.LAYERS) * z.STEPS * f.W * 4)
            y = np.fromfile(h, dtype="<f4", count=len(seq) * f.W).reshape(len(seq), f.W)
            out.append(y[ix])
    x = np.stack(out)
    if (
        x.shape != (96, 6, f.W)
        or not np.isfinite(x).all()
        or not np.array_equal(x[::2, :2], x[1::2, :2])
    ):
        raise ValueError("Changed boundary or noncausal prefix")
    return x


def normalization(base):
    tab = {t.name: t for t in base.tensors}
    return tab["blk.23.attn_norm.weight"].data.ravel(), float(
        base.fields["mistral3.attention.layer_norm_rms_epsilon"].contents()
    )


def aligned(gg):
    import numpy as np

    _, ref, paths = d.original("padded")
    _, other, inputs = z.r.deployment(c.BASE)
    if ref["model"] != other["model"]:
        raise ValueError("Different base model")
    books = []
    for x, pair in ((ref, paths), (other, inputs)):
        f.r.t.a.verify(x, pair)
        book = gg.GGUFReader(str(pair[1]))
        if book.fields["adapter.lora.alpha"].contents() != f.a.ALPHA:
            raise ValueError("Adapter scale changed")
        books.append({v.name: v.data for v in book.tensors})
    for name in set(books[0]) | set(books[1]):
        if not name.startswith("blk.23.") and not np.array_equal(
            books[0].get(name), books[1].get(name)
        ):
            raise ValueError("Different calibration weights")
    return gg.GGUFReader(str(paths[0])), books[0]


def mask(rows):
    import numpy as np

    v = np.ones((len(f.LAYERS), f.GROUPS), dtype=bool)
    for k, kept in zip(f.LAYERS, rows, strict=True):
        v[k, kept] = False
    return v


def features(split):
    import numpy as np

    import bit_tensors

    z.checked(split, verify=True)
    gg = bit_tensors.library()
    base, weights = aligned(gg)
    tab = {t.name: t for t in base.tensors}
    gain, eps = normalization(base)
    end = boundary(z.marker(split).with_suffix(".bin"), split).reshape(-1, f.W)
    scale, dual = linear.derivative(end, gain, eps)
    reference = (end * scale).reshape(2, 48, 6, f.W).transpose(0, 2, 1, 3).copy()
    a = np.empty((2, 6, len(f.LAYERS) * f.GROUPS, 48, f.W), dtype="f")
    for k in f.LAYERS:
        x = source.pos.inputs(k, split)
        writes, raw = f.contributions(gg, tab, weights, k, x, eps)
        y = linear.project(writes, end, scale, dual)
        lo = k * f.GROUPS
        a[:, :, lo : lo + f.GROUPS] = y.reshape(f.GROUPS, 2, 48, 6, f.W).transpose(
            1, 3, 0, 2, 4
        )
        del writes, raw, y
        print("Aligned", split, k, flush=True)
    return a, reference


def run(split):
    import numpy as np

    train = split == z.FIT
    if split not in (z.HELD, z.FIT):
        raise ValueError("Wrong split")
    target, check = (READY, checked) if train else (TEST, tested)
    if target.exists():
        return check()
    cfg = config(split)
    ROOT.mkdir(parents=True, exist_ok=True)
    masks = {k: mask(v) for k, v in initial().items()}
    a, ref = features(split)
    doc = {}
    if train:
        obj = linear.objectives(a, ref, len(f.LAYERS))
        keep = {}
        history = {}
        for m, (method, n) in LAYOUT.items():
            chosen, history[m] = linear.optimize(obj[method], masks["joint" + str(n)])
            masks[m] = chosen
            keep[m] = [np.flatnonzero(~row).tolist() for row in chosen]
            print("Frozen", m, history[m], flush=True)
        doc.update(keep=keep, descent=history)
    else:
        masks.update({m: mask(v) for m, v in checked()["keep"].items()})
    doc["errors"] = linear.measure(a, ref, masks)
    if train:
        for m, v in masks.items():
            test = mean(linear.profile(doc["errors"][m]))
            if not math.isclose(
                linear.score(obj["carry"], v), test, rel_tol=1e-4, abs_tol=1e-10
            ):
                raise ValueError("Accumulated vector and group scores differ")
    # Verify the undo operation on every position, including the largest shifts.
    flat = a.reshape(12, len(f.LAYERS) * f.GROUPS, -1)
    back = 0.0
    for table, state in zip(flat, ref.reshape(12, -1), strict=True):
        delta = np.stack([v.ravel() for v in masks.values()]).astype("f") @ table
        back = max(
            back,
            float(np.max(abs((state - delta) + delta - state)))
            / max(1e-12, float(np.max(abs(state)))),
        )
    doc["rollback"] = back
    j.c.save(target, cfg, doc, check)
    print(
        "Validated",
        split,
        {k: round(mean(linear.profile(v)), 6) for k, v in doc["errors"].items()},
        flush=True,
    )


def jobs():
    from campaign import Work

    for name, path, priors in (
        (z.FIT, READY, [previous.READY]),
        (z.HELD, TEST, [READY]),
    ):
        yield Work(
            "carry-groups-" + name,
            path,
            ("flock", ".local/budget-gram.lock", "./run-block-cut", "--carry", name),
            (*priors, z.marker(name)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
