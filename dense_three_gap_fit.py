"""Distill the missing late computation into seven vacant final down-projection ranks."""

import math
from pathlib import Path

import dense_three_gap_states as paired
from binding_portable import checksum
from dense_three_boundary import LABELS
from width_study import read

SCRIPT = Path(__file__)
cut = paired.cut
ROOT = paired.ROOT
READY = ROOT / "edits.json"
BASE, SHORT, RESET = cut.FULL, cut.CUT, cut.RESET
MATCH, READOUT, WRONG = EDITS = ("late", "tokens", "permuted")
ORDER = (BASE, SHORT, *EDITS, RESET)
RIDGE = 0.002
SEED = 76182
SLOTS = (7, 9, 10, 11, 12, 14, 15)


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown residual edit")
    return ROOT / (arm + ".lora.gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "paired": checksum(paired.SCRIPT),
        "files": read(cut.READY)["digest"],
        "rank": list(SLOTS),
        "ridge": RIDGE,
        "seed": SEED,
        "data": [read(paired.marker(a))["digest"] for a in paired.ARMS],
    }


def checked(file=READY):
    doc = cut.parent.STORE.load(file, config())
    ref = cut.ADAPTER.read_bytes()
    if (
        set(doc["files"]) != set(EDITS)
        or set(doc["error"]) != set(EDITS)
        or len(set(doc["files"].values())) != 3
    ):
        raise ValueError("Missing repair")
    for arm, sha in doc["files"].items():
        data = path(arm).read_bytes()
        errors = doc["error"][arm]
        if (
            sha != checksum(path(arm))
            or data == ref
            or len(data) != len(ref)
            or len(errors) != 6
            or any(not 0 <= v < math.inf for v in errors)
        ):
            raise ValueError("Invalid size or residual measurement")
    return doc


def deployment(arm):
    if arm not in ORDER:
        raise ValueError("Unknown late repair")
    if arm not in EDITS:
        return cut.deployment(arm)
    n, ref, files, v = cut.deployment(SHORT)
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), v


def permutation(splits, seed=SEED):
    import numpy as np

    rng = np.random.default_rng(seed)
    ids = []
    for n in splits:
        if n < 2:
            raise ValueError("A phase needs two or more cases")
        perm = rng.permutation(n)
        result = np.empty_like(perm)
        result[perm] = np.roll(perm, 1)
        ids.extend((result + len(ids)).tolist())
    return np.asarray(ids)


def directions(y, readout):
    import numpy as np

    def principal(z, n):
        # Work on the residual width, avoiding a full activation-to-output map.
        _, v = np.linalg.eigh(z.T @ z)
        return v[:, -n:]

    if readout.shape != (y.shape[1], 5) or y.shape[1] < len(SLOTS):
        raise ValueError("Wrong vocabulary directions")
    e, r = np.linalg.qr(readout)
    if np.min(abs(np.diag(r))) < 1e-9:
        raise ValueError("Dependent answer rows")
    full = principal(y, len(SLOTS))
    rest = y - (y @ e) @ e.T
    basis = np.column_stack((e, principal(rest, 2)))
    if not np.allclose(basis.T @ basis, np.eye(len(SLOTS)), atol=1e-7):
        raise ValueError("Missing complementary directions")
    return full, basis


def solve(x, y, readout, splits, ridge=RIDGE):
    import numpy as np

    if len(x) != sum(splits) or len(x) != len(y) or not 0 < ridge < 1:
        raise ValueError("Wrong number of paired captures")
    full, aligned = directions(y, readout)
    target = y @ aligned
    rhs = np.column_stack((y @ full, target, target[permutation(splits)]))
    gram = x @ x.T
    penalty = ridge * np.trace(gram) / len(x)
    if not penalty > 0:
        raise ValueError("No input energy")
    gram.flat[:: len(x) + 1] += penalty
    weights = x.T @ np.linalg.solve(gram, rhs)
    return list(
        zip(np.split(weights, 3, axis=1), (full, aligned, aligned), strict=True)
    )


def fill(a, b, w, v):
    import numpy as np

    slots = list(SLOTS)
    if (
        a.shape[0] != 16
        or b.shape[1] != 16
        or a[slots].any()
        or b[:, slots].any()
        or w.shape != (a.shape[1], len(slots))
        or v.shape != (b.shape[0], len(slots))
    ):
        raise ValueError("Ranks in use or incompatible projection")
    # The file's alpha is two and the block rank is sixteen.
    left, right = a.copy(), b.copy()
    scale = np.sqrt(
        8 * np.max(abs(v), axis=0) / np.maximum(1e-20, np.max(abs(w), axis=0))
    )
    left[slots] = (w * scale).T
    right[:, slots] = 8 * v / scale
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Adapter overflow")
    return left, right


def run():
    if READY.exists():
        return checked()
    import numpy as np

    import bit_tensors

    gg = bit_tensors.library()
    cut.depth.tr.r.t.a.verify(cut.checked()["short"], (cut.MODEL, cut.ADAPTER))
    cfg = config()

    def load(arm):
        return np.memmap(
            paired.checked(arm),
            dtype="<f4",
            mode="r",
            shape=(paired.N, paired.STRIDE // 4),
        )

    small, full = load(SHORT), load(BASE)
    x = small[:, 1 : 1 + paired.D].astype(float)
    y = full[:, -paired.W :].astype(float) - small[:, -paired.W :]
    if not np.array_equal(small[:, 0], full[:, 0]) or not np.isfinite(y).all():
        raise ValueError("Changed earlier activations")
    tensors = {z.name: z for z in gg.GGUFReader(str(cut.MODEL)).tensors}
    emb = tensors["token_embd.weight"]
    codes = emb.data.reshape(131072, -1)[[2, *LABELS.values()]]
    axes = (
        gg.quants.dequantize(codes, emb.tensor_type)
        .reshape(5, paired.W)
        .T.astype(float)
    )
    axes *= tensors["output_norm.weight"].data.reshape(-1, 1)
    axes /= np.linalg.norm(axes, axis=0)
    adapter = gg.GGUFReader(str(cut.ADAPTER))
    if adapter.fields["adapter.lora.alpha"].contents() != 2:
        raise ValueError("Unexpected scaling")
    a, b = ("blk.14.ffn_down.weight" + s for s in (cut.fit.w.A, cut.fit.w.B))
    old = {v.name: v.data.copy() for v in adapter.tensors}
    doc = {"files": {}, "error": {}}

    def score(error):
        values = []
        for basis in (None, axes):
            res, ref = (error, y) if basis is None else (error @ basis, y @ basis)
            for z, u in zip(
                np.split(res, np.cumsum(paired.SPLITS[:-1])),
                np.split(ref, np.cumsum(paired.SPLITS[:-1])),
                strict=True,
            ):
                values.append(float(np.linalg.norm(z) / np.linalg.norm(u)))
        return values

    for arm, (w, v) in zip(EDITS, solve(x, y, axes, paired.SPLITS), strict=True):
        new = old.copy()
        new[a], new[b] = fill(old[a], old[b], w, v)
        cut.fit.w.pair.write(gg, path(arm), new)
        saved = {v.name: v.data for v in gg.GGUFReader(str(path(arm))).tensors}
        slots = list(SLOTS)
        reconstructed = (
            (x @ saved[a][slots].astype(float).T)
            @ saved[b][:, slots].astype(float).T
            / 8
        )
        doc["files"][arm] = checksum(path(arm))
        doc["error"][arm] = score(y - reconstructed)
        print("Verified saved repair", arm, doc["error"][arm], flush=True)
    cut.parent.STORE.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "late-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--late-fit"),
        (cut.READY, *(paired.marker(a) for a in paired.ARMS)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
