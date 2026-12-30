"""Program the tied three-bit table to preserve a subspace of output scores."""

import math
import subprocess
from pathlib import Path

import rule_vote_bits as v
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = v.ROOT / "round"
SOURCE = Path("rule_vote_round.cpp")
EXE = ROOT / "coordinate"
BASIS = ROOT / "directions.bin"
DONE = ROOT / "export.json"
PARENT = v.GUIDED
ARMS = ("round-directed", "round-matched")
reset = "round-origin"
CONTROLS = {
    k: (PARENT, v.PARENT, v.SHUFFLE, *(a for a in ARMS if a != k)) for k in ARMS
}
SEED = 317051
RANK = 16


def model(k):
    if k not in ARMS:
        raise ValueError("Unregistered update")
    return ROOT / (k + ".base.gguf")


def path(k):
    model(k)
    return v.path(PARENT)


def config():
    return {
        "version": 1,
        "base": read(v.DONE)["digest"],
        "calibration": v.config(),
        "rank": RANK,
        "seed": SEED,
        "source": checksum(SOURCE),
        "binary": checksum(EXE),
    }


def build():
    import rule_verdict_cpu as cpu

    lib = cpu.runner.BUILD
    tmp = EXE.with_suffix(".partial")
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-Wall",
            "-O3",
            f"-I{lib.LIB / 'ggml/include'}",
            f"-L{lib.BIN}",
            f"-Wl,-rpath,{lib.BIN}",
            str(SOURCE),
            "-lggml-cpu",
            "-lggml-base",
            "-o",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(EXE)


def directions(x):
    """Uncentered PCA weighted by the activation energy along each component."""
    import numpy as np

    z = x.astype("d")
    values, left = np.linalg.eigh(z @ z.T)
    if values[-RANK] <= 0 or not np.isfinite(values).all():
        raise ValueError("Insufficient signal")
    basis = z.T @ left[:, -RANK:] / len(x) ** 0.5
    return np.ascontiguousarray(basis, dtype="<f4"), float(
        values[-RANK:].sum() / values.sum()
    )


def states():
    import numpy as np

    import rule_vote_wait as w

    w.tr.checked()
    w.checked(v.s.width)
    out = []
    for file, n in ((w.tr.TRACE, 216), (w.marker(v.s.width).with_suffix(".bin"), 108)):
        x = np.memmap(file, mode="r", dtype="<f4", shape=(2 * n, w.tr.STRIDE // 4))[
            :, -3076:-4
        ].copy()
        if x.shape != (2 * n, 3072) or not np.isfinite(x).all():
            raise ValueError("Unexpected capture")
        out.append(x)
    return np.vstack([np.split(x, 2)[fold] for fold in (0, 1) for x in out])


def table(gg, file, kind):
    q = gg.GGUFReader(str(file))
    t = next(t for t in q.tensors if t.name == v.VOCAB)
    if t.tensor_type.name != kind or t.n_elements != 131072 * 3072:
        raise ValueError("Wrong vocabulary layout")
    return t


def patch(k):
    return ROOT / (k + ".q3")


def refine(x, wide, original):
    basis, fraction = directions(x[:324])
    basis.tofile(BASIS)
    result = subprocess.check_output(
        [EXE, wide, original, BASIS, *(patch(k) for k in ARMS), str(SEED)], text=True
    )
    counts, *energies = result.splitlines()
    info = {
        "counts": list(map(int, counts.split())),
        "energy": [list(map(float, line.split())) for line in energies],
        "fraction": fraction,
        "basis": checksum(BASIS),
    }
    print("Refined", info, flush=True)
    return info


def measure(gg, x, tables):
    """Independent full-vocabulary projection on fixed normalized vectors after reload."""
    import numpy as np

    n = len(x)
    maxima = np.full((len(tables), n), -np.inf)
    winners = np.full_like(maxima, -1, dtype=int)
    sums = np.zeros((len(tables), n), dtype="d")
    bound = np.zeros((len(tables), n), dtype="d")
    for start in range(0, 131072, 1024):
        ref = None
        for i, t in enumerate(tables):
            raw = t.data.reshape(131072, -1)[start : start + 1024]
            weights = gg.dequantize(raw, t.tensor_type)
            scores = x @ weights.T
            if ref is None:
                ref = scores
            diff = scores - ref if i else scores
            sums[i] += np.sum(diff * diff, axis=1, dtype="d")
            bound[i] = np.maximum(bound[i], np.max(np.abs(diff), axis=1))
            where = scores.argmax(axis=1)
            top = scores[np.arange(n), where]
            better = top > maxima[i]
            winners[i, better] = where[better] + start
            maxima[i, better] = top[better]
    if not np.isfinite(sums).all() or (winners < 0).any():
        raise ValueError("Invalid projection")
    out = {}
    for i, k in enumerate((PARENT, *ARMS), 1):
        out[k] = []
        for sl in (slice(0, 216), slice(216, 324), slice(324, 540), slice(540, 648)):
            out[k].append(
                [
                    float(np.sqrt(sums[i, sl].sum() / sums[0, sl].sum())),
                    float(bound[i, sl].mean()),
                    int(np.count_nonzero(winners[i, sl] != winners[0, sl])),
                ]
            )
    return out


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    base = v.records()["files"][PARENT]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data["files"]) != set(ARMS)
        or set(data["scores"]) != {PARENT, *ARMS}
        or checksum(BASIS) != data["fit"]["basis"]
    ):
        raise ValueError("Inconsistent fitted files")
    rows, n = data["fit"]["counts"]
    before, after, control = data["fit"]["energy"]
    if not (
        0 < rows <= 131072
        and rows <= n <= rows * 24
        and 0 < data["fit"]["fraction"] <= 1
        and 0 <= after[0] < before[0]
        and before[2] == 0
        and after[2] > 0
        and math.isclose(after[2], control[2], rel_tol=1e-8)
    ):
        raise ValueError("Unmatched coordinates or invalid objective")
    seen = {base["model"]}
    for k in ARMS:
        rec = data["files"][k]
        if (
            rec["model"] in seen
            or rec != {**base, "model": rec["model"]}
            or model(k).stat().st_size + path(k).stat().st_size != base["bytes"]
            or checksum(path(k)) != base["sha256"]
        ):
            raise ValueError("Changed deployment")
        seen.add(rec["model"])
    for rows in data["scores"].values():
        for (ratio, peak, changed), count in zip(
            rows, (216, 108, 216, 108), strict=True
        ):
            if (
                not all(0 <= v < math.inf for v in (ratio, peak))
                or not 0 <= changed <= count
            ):
                raise ValueError("Invalid measurement")
    return data


def run():
    import numpy as np

    import bit_tensors

    ROOT.mkdir(exist_ok=True, parents=True)
    gg = bit_tensors.library()
    build()
    cfg = config()
    x = states()
    base = v.records()["files"][PARENT]
    original = v.model(PARENT)
    wide = v.s.model(v.PARENT)

    def verify():
        if (
            checksum(original) != base["model"]
            or checksum(wide) != v.s.records()["files"][v.PARENT]["model"]
            or config() != cfg
        ):
            raise ValueError("Source changed")

    verify()
    fit = refine(x, wide, original)
    reference = table(gg, wide, "Q6_K")
    start = table(gg, original, "Q3_K")
    tables = [reference, start]
    files = {}
    for k in ARMS:
        blob = np.memmap(patch(k), dtype="u1", mode="r")
        if len(blob) != start.n_bytes:
            raise ValueError("Missing weights")
        sha = v.c.w.copy_changed(original, model(k), {int(start.data_offset): blob})
        t = table(gg, model(k), "Q3_K")
        if not np.array_equal(t.data.ravel(), blob) or not np.array_equal(
            t.data.reshape(-1, 110)[:, 96:], start.data.reshape(-1, 110)[:, 96:]
        ):
            raise ValueError("Changed scales or corrupted codes")
        files[k] = {**base, "model": sha}
        tables.append(t)
        print("Reloaded", k, files[k]["bytes"], flush=True)
    data = {"fit": fit, "files": files, "scores": measure(gg, x, tables)}
    print("Fixed-state results", data["scores"], flush=True)
    verify()
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)


if __name__ == "__main__":
    run()
