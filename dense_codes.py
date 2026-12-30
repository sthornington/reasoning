"""Correct the tied table and all FFN inputs on the uncut dense model."""

import math
import subprocess

import dense_repack as d
import rule_vote_recode as earlier
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = d.ROOT
DONE = ROOT / "edits.json"
SEED = 317091
N = 8448
TABLE = d.bits.VOCAB
EDIT = ROOT / "correct"
CPP = EDIT.with_suffix(".cpp")
VOCAB = ROOT / "correct-table"
TCPP = VOCAB.with_suffix(".cpp")


def source():
    text = earlier.source()
    if text.count("vocab<=7680") != 1:
        raise ValueError("Review changed row limit")
    return text.replace("vocab<=7680", "vocab<=8448")


def build():
    import rule_verdict_cpu as cpu

    lib = cpu.runner.BUILD
    for src, dest, body in (
        (CPP, EDIT, source()),
        (TCPP, VOCAB, earlier.r.SOURCE.read_text()),
    ):
        src.write_text(body)
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-Wall",
                "-O3",
                f"-I{lib.LIB / 'ggml/include'}",
                f"-L{lib.BIN}",
                f"-Wl,-rpath,{lib.BIN}",
                str(src),
                "-lggml-cpu",
                "-lggml-base",
                "-o",
                str(dest),
            ],
            check=True,
        )


def views(x):
    """Four equally weighted state groups and their counterfactual changes."""
    import numpy as np

    if x.ndim != 2 or len(x) not in (256, 512) or not np.isfinite(x).all():
        raise ValueError("Wrong sample")
    groups = np.split(x, 4)
    tools = groups[3].reshape(-1, 8, x.shape[1])
    return [
        *groups,
        *(a[::2] - a[1::2] for a in groups[:3]),
        (tools[:, [0, 0, 3, 7]] - tools[:, [2, 4, 6, 5]]).reshape(-1, x.shape[1]),
    ]


def calibration(x):
    import numpy as np

    if len(x) != 512:
        raise ValueError("Wrong fitting split")
    rows = views(x.astype("d"))
    lengths = [np.linalg.norm(r) for r in rows]
    if not all(v > 0 and math.isfinite(v) for v in lengths):
        raise ValueError("Degenerate comparison")
    return np.vstack([r / v for r, v in zip(rows, lengths, strict=True)])


def config():
    if CPP.read_text() != source() or TCPP.read_text() != earlier.r.SOURCE.read_text():
        raise ValueError("Changed correction")
    return {
        "version": 1,
        "seed": SEED,
        "input": d.PIN,
        "source": d.source(),
        "packed": d.packed(),
        "capture": read(d.TRACED),
        "tools": [checksum(p) for p in (CPP, EDIT, TCPP, VOCAB)],
    }


def patch(k, i):
    return ROOT / (k + "." + str(i) + ".codes")


def fit(gg, wide, tables):
    import numpy as np

    import rule_vote_wait as w

    stride = w.tr.STRIDE // 4
    data = np.memmap(d.TRACE, mode="r", dtype="<f4", shape=(768, stride))
    matrices = {}
    for i in range(27):
        if i == 26:
            x = data[:, -3076:-4]
            keys = [TABLE]
        else:
            scale = wide[f"blk.{i}.ffn_norm.weight"].data.ravel()
            x = (w.f.normalize(data[:, 6144 * i : 6144 * i + 3072]) * scale).astype("f")
            keys = d.bits.inputs(i)
        basis, energy = earlier.r.directions(calibration(x[:512]))
        file = ROOT / f"{i}.basis"
        basis.tofile(file)
        for k in keys:
            t = tables[k]
            if (
                t.tensor_type.name != "Q3_K"
                or t.n_bytes != (131072 if k == TABLE else N) * 1320
            ):
                raise ValueError("Wrong matrix")
            paths = [patch(k, j) for j in range(2)]
            cmd = [
                VOCAB if k == TABLE else EDIT,
                d.SOURCE,
                d.model(d.PACKED),
                file,
                *paths,
                str(SEED + len(matrices)),
            ]
            if k != TABLE:
                cmd.extend([str(N), k])
            counts, *stats = subprocess.check_output(cmd, text=True).splitlines()
            for p in paths:
                if p.stat().st_size != t.n_bytes:
                    raise ValueError("Short edit")
            matrices[k] = {
                "counts": list(map(int, counts.split())),
                "energy": [list(map(float, row.split())) for row in stats],
                "basis": checksum(file),
                "fraction": energy,
                "files": [checksum(p) for p in paths],
            }
        print("Optimized", i, len(matrices), flush=True)
    return matrices


def selection(k):
    _a, b, c, e, f = d.ARMS
    if k not in d.ARMS:
        raise ValueError("Unknown file")
    return {
        name: int(k in (b, e))
        for name in d.KEYS
        if k == f or ((name == TABLE) == (k in (c, e)))
    }


def deploy(gg, k, tables, mats, *, subset=None, patches=patch):
    import numpy as np

    edits = {}
    if (k in (*d.SUBSETS, *d.DECISIONS, *d.FLOW)) != (subset is not None):
        raise ValueError("Wrong correction plan")
    chosen = selection(k) if subset is None else subset
    for key, index in chosen.items():
        file = patches(key, index)
        if checksum(file) != mats[key]["files"][index]:
            raise ValueError("Changed patch")
        edits[int(tables[key].data_offset)] = np.memmap(file, mode="r", dtype="u1")
    dest = d.model(k)
    if dest.exists():
        existing = gg.GGUFReader(str(dest))
        for t in existing.tensors:
            if not np.array_equal(
                t.data.ravel(),
                edits.get(int(t.data_offset), tables[t.name].data.ravel()),
            ):
                raise ValueError("Conflicting prior deployment")
    sha = d.bits.c.w.copy_changed(d.model(d.PACKED), dest, edits)
    new = gg.GGUFReader(str(dest))
    if {t.name for t in new.tensors} != set(tables):
        raise ValueError("Different tensors")
    for t in new.tensors:
        old = tables[t.name]
        if (
            old.data_offset != t.data_offset
            or old.tensor_type != t.tensor_type
            or not np.array_equal(old.shape, t.shape)
            or not np.array_equal(
                t.data.ravel(), edits.get(int(t.data_offset), old.data.ravel())
            )
        ):
            raise ValueError("Changed unrelated bytes")
        if t.name in chosen and not np.array_equal(
            t.data.reshape(-1, 110)[:, 96:], old.data.reshape(-1, 110)[:, 96:]
        ):
            raise ValueError("Changed scales")
    print("Reloaded", k, dest.stat().st_size, flush=True)
    return dict(d.packed(), model=sha)


def records(file=DONE):
    doc = read(file)
    data = doc["data"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data["files"]) != set(d.ARMS)
        or set(data["matrices"]) != set(d.KEYS)
    ):
        raise ValueError("Changed deployment")
    packed = doc["config"]["packed"]
    seen = {d.WEIGHTS, packed["model"]}
    for k, info in data["files"].items():
        if (
            info != dict(packed, model=info["model"])
            or d.model(k).stat().st_size != info["bytes"]
            or info["model"] in seen
        ):
            raise ValueError("Wrong participant")
        seen.add(info["model"])
    for name, info in data["matrices"].items():
        rows, n = info["counts"]
        start, after, control = info["energy"]
        if not (
            0 < rows <= (131072 if name == TABLE else N)
            and rows <= n <= 24 * rows
            and start[0] > after[0] >= 0
            and start[2] == 0
            and after[2] > 0
            and math.isclose(after[2], control[2], rel_tol=1e-8)
            and 0 < info["fraction"] <= 1
        ):
            raise ValueError("Bad correction or control")
    return data


def run():
    import bit_tensors

    if DONE.exists():
        records()
        return
    d.traced()
    build()
    cfg = config()

    def verify():
        if (
            cfg != config()
            or checksum(d.SOURCE) != d.WEIGHTS
            or checksum(d.model(d.PACKED)) != d.packed()["model"]
        ):
            raise ValueError("Source changed")

    verify()
    gg = bit_tensors.library()
    wide, tables = (
        {t.name: t for t in gg.GGUFReader(str(path)).tensors}
        for path in (d.SOURCE, d.model(d.PACKED))
    )
    mats = fit(gg, wide, tables)
    files = {k: deploy(gg, k, tables, mats) for k in d.ARMS}
    verify()
    d.traced()
    data = {"files": files, "matrices": mats}
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)


if __name__ == "__main__":
    run()
