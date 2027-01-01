"""Learn only which output alphabet is requested. Never condition on the right answer."""

import sys
from pathlib import Path

import dense_three_boundary as boundary
import dense_three_readapt_trial as prior
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
cap, old = prior.cap, prior.fit
ROOT = cap.ROOT / "alphabet"
W, GAIN, RIDGE = old.W, 12.0, old.old.RIDGE
BASE, ROUTE, BOTH, SWAP, RESET = ORDER = (
    "zero",
    "requested",
    "common",
    "opposite",
    "restore",
)
EDITS = ORDER[1:-1]
TOKENS = [boundary.LABELS[k] for k in ("YES", "NO", "A", "B")] + [19267, 1488, 2]


def marker(c):
    if c not in cap.CUTS:
        raise ValueError("Unexpected physical cut")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unregistered alphabet treatment")
    return marker(c).with_name(c + "-" + (BASE if a == RESET else a) + ".head")


def original(c):
    return old.head(c, old.TRANSPORT)


def config(c):
    return {
        "driver": checksum(SCRIPT),
        "cut": c,
        "readout": checksum(original(c)),
        "reader": read(old.marker(c))["digest"],
        "parent": cap.export.fit.fit.parent.config()["parent"]["model"],
        "captures": [read(cap.marker(c, p))["digest"] for p in cap.PANELS],
        "implementation": [
            checksum(m.SCRIPT) for m in (old, cap, cap.basis, cap.twin.data)
        ],
        "tokens": TOKENS,
        "ridge": RIDGE,
        "gain": GAIN,
    }


def axes(vocab):
    """One common shift for both signs in each pair, controlling three other rows."""
    import numpy as np

    if vocab.ndim != 2 or len(vocab) != 7 or not np.isfinite(vocab).all():
        raise ValueError("Unexpected output vocabulary")
    target = GAIN * np.array([[1, 1, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0]], float)
    out = (target @ np.linalg.pinv(vocab.T)).astype("<f4")
    if not np.allclose(out @ vocab.T, target, atol=2e-5, rtol=0):
        raise ValueError("Could not separate format from sign in the residual")
    return out


def embedding():
    import bit_tensors

    gg = bit_tensors.library()
    source = cap.export.pack.rank.fit.parent()[0]
    if checksum(source) != cap.export.fit.fit.parent.config()["parent"]["model"]:
        raise ValueError("Changed embedding source")
    ts = {t.name: t for t in gg.GGUFReader(str(source)).tensors}
    if "output.weight" in ts:
        raise ValueError("Untied vocabulary")
    emb = ts["token_embd.weight"]
    rows = emb.data.reshape(131072, -1)[TOKENS]
    mat = (
        gg.quants.dequantize(rows, emb.tensor_type)
        .reshape(len(TOKENS), W)
        .astype(float)
    )
    return mat * ts["output_norm.weight"].data.ravel().astype(float)


def fit(x, guard, word):
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    if (
        x.ndim != 3
        or word.shape != (x.shape[1],)
        or word.dtype != np.bool_
        or word.all()
        or not word.any()
    ):
        raise ValueError("Missing or inconsistent answer formats")
    z = old.old.maths.solver.project(x.reshape(-1, x.shape[-1]), guard)
    target = np.tile(np.column_stack([word, ~word]), (len(x), 1))
    g = z.T @ z
    g.flat[:: len(g) + 1] += RIDGE * g.trace() / len(z)
    v = cho_solve(cho_factor(g, lower=True), z.T @ target).T.astype("<f4")
    if not np.isfinite(v).all() or np.max(np.abs(guard @ v.T)) >= 1e-4:
        raise ValueError("Unprotected command directions")
    return v


def variants(v, out):
    import numpy as np

    if v.shape != out.shape or len(v) != 2:
        raise ValueError("Missing paired direction")
    common = np.repeat(out.mean(axis=0, keepdims=True), 2, axis=0)
    return {
        a: np.vstack([v, u]).astype("<f4")
        for a, u in zip(
            ORDER[:-1], (np.zeros_like(out), out, common, out[::-1]), strict=True
        )
    }


def load(c):
    import numpy as np

    cap.validate_inputs()
    qs = cap.twin.data.questions()
    index = cap.twin.data.pairs(qs)
    keys = sorted(index, key=index.get)
    word = np.array([key[-1] == "word" for key in keys])
    folds = np.array([key[1] % 4 for key in keys])
    if word.sum() != 512 or len(word) != 1536 or set(folds) != set(range(4)):
        raise ValueError("Different training design")
    x = np.stack([cap.basis.states(cap.stage(c, p).checked())[0] for p in cap.VIEWS])
    path = cap.stage(c, cap.GUARD).checked()
    guard = (
        np.fromfile(path, dtype="<f4", count=96 * (W + 12))
        .reshape(96, -1)[:, :W]
        .astype(float)
    )
    if x.shape != (4, len(keys), W):
        raise ValueError("Changed training activations")
    return x, guard, word, folds


def held(x, guard, word, folds):
    import numpy as np

    expected = np.where(word, 1, -1)
    predicted = np.full(x.shape[:2], np.nan)
    for k in range(4):
        test = folds == k
        v = fit(x[:, ~test], guard, word[~test])
        predicted[:, test] = x[:, test] @ (v[0].astype(float) - v[1])
    if not np.isfinite(predicted).all():
        raise ValueError("Incomplete scenario folds")
    correct = predicted * expected > 0
    return [int((correct.all(axis=0) & subset).sum()) for subset in (word, ~word)]


def checked(c, file=None):
    import math
    import struct

    doc = old.STORE.load(file or marker(c), config(c))
    source = original(c).read_bytes()
    if (
        set(doc["files"]) != set(ORDER[:-1])
        or len(set(doc["files"].values())) != 4
        or not 0 <= doc["drift"] < 1e-4
        or any(not 0 <= v <= b for v, b in zip(doc["held"], (512, 1024), strict=True))
    ):
        raise ValueError("Invalid alphabet fit")
    tails = {}
    for a, sha in doc["files"].items():
        p = head(c, a)
        raw = p.read_bytes()
        tails[a] = raw[len(source) :]
        if (
            sha != checksum(p)
            or not raw.startswith(source)
            or len(tails[a]) != 16 * W
            or not all(math.isfinite(v) for (v,) in struct.iter_unpack("<f", tails[a]))
        ):
            raise ValueError("Changed comparison or extra weights")
    if any(t[: 8 * W] != tails[BASE][: 8 * W] for t in tails.values()) or any(
        tails[BASE][8 * W :]
    ):
        raise ValueError("Different inputs or nonzero control")
    u = tails[ROUTE][8 * W :]
    if (
        tails[SWAP][8 * W :] != u[4 * W :] + u[: 4 * W]
        or tails[BOTH][8 * W : 12 * W] != tails[BOTH][12 * W :]
    ):
        raise ValueError("Wrong control")
    return doc


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    old.checked(c)
    initial = config(c)
    x, guard, word, folds = load(c)
    out = axes(embedding())
    cross = held(x, guard, word, folds)
    v = fit(x, guard, word)
    drift = float(np.max(np.abs(guard @ v.T)))
    ROOT.mkdir(exist_ok=True, parents=True)
    source = original(c).read_bytes()
    hashes = {}
    for a, r in variants(v, out).items():
        p = head(c, a)
        p.write_bytes(source + r.tobytes())
        hashes[a] = checksum(p)
    if initial != config(c):
        raise ValueError("Changed fit inputs")
    old.STORE.save(
        marker(c),
        initial,
        {"held": cross, "drift": drift, "files": hashes},
        lambda f: checked(c, f),
    )
    print("Verified format fit", c, cross, drift, flush=True)


def job(c):
    from campaign import Work

    return Work(
        "alphabet-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--alphabet-fit", c),
        (old.marker(c), cap.marker(c, cap.PANELS[-1])),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
