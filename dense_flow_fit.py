"""Fit legal codes on the actual compressed inputs and the paired parent targets."""

import math
import subprocess

import dense_flow as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d, e = f.d, f.t.edits
PAIRED, LOCAL, AWAY, MATCHED = d.FLOW
SIGNS = {PAIRED: 1, LOCAL: 0, AWAY: -1}
SEED = 317193
RANK = 16
CPP = f.ROOT / "correct.cpp"
EXE = f.ROOT / "correct"
KEYS = tuple(k for i in range(26) for k in d.bits.inputs(i))


def source():
    code = e.source()
    replacements = (
        ("std::array<Projection, dim> x;", "std::array<Projection, dim> x, drift;"),
        (
            "sizeof(x)) && basis.peek()==EOF",
            "sizeof(x)) && basis.read(reinterpret_cast<char *>(drift.data()),sizeof(drift)) && basis.peek()==EOF",
        ),
        (
            "residual[r]+=(base[j]-source[j])*x[j][r];",
            "{residual[r]+=(base[j]-source[j])*x[j][r]; residual[r]+=source[j]*drift[j][r];}",
        ),
        (
            "delta[r]+=float(err)*x[j][r];",
            "{delta[r]+=float(err)*x[j][r]; delta[r]+=source[j]*drift[j][r];}",
        ),
    )
    for old, new in replacements:
        if code.count(old) != 1:
            raise ValueError("Changed native encoder")
        code = code.replace(old, new)
    return code


def build():
    import rule_verdict_cpu as cpu

    lib = cpu.runner.BUILD
    f.ROOT.mkdir(exist_ok=True, parents=True)
    CPP.write_text(source())
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-Wall",
            "-O3",
            f"-I{lib.LIB / 'ggml/include'}",
            f"-L{lib.BIN}",
            f"-Wl,-rpath,{lib.BIN}",
            str(CPP),
            "-lggml-cpu",
            "-lggml-base",
            "-o",
            str(EXE),
        ],
        check=True,
    )


def bases(parent, compressed):
    """Return student directions and (student minus parent) in one sample basis."""
    import numpy as np

    if (
        parent.shape != compressed.shape
        or len(parent) != 512
        or parent.ndim != 2
        or not np.isfinite(parent).all()
        or not np.isfinite(compressed).all()
    ):
        raise ValueError("Invalid activation pair")
    x = e.calibration(compressed)
    a, b = e.views(compressed.astype("d")), e.views(parent.astype("d"))
    delta = np.vstack([(s - p) / np.linalg.norm(s) for s, p in zip(a, b, strict=True)])
    vals, left = np.linalg.eigh(x @ x.T)
    if vals[-RANK] <= 0 or not np.isfinite(vals).all():
        raise ValueError("Singular fit")
    project = left[:, -RANK:] / len(x) ** 0.5
    student = np.ascontiguousarray(x.T @ project, dtype="<f4")
    drift = np.ascontiguousarray(delta.T @ project, dtype="<f4")
    if not np.isfinite(drift).all():
        raise ValueError("Invalid displacement")
    return student, drift, float(sum(vals[-RANK:]) / sum(vals))


def config():
    if CPP.read_text() != source():
        raise ValueError("Changed code solver")
    return {
        "version": 1,
        "seed": SEED,
        "directions": SIGNS,
        "fit_count": 512,
        "inputs": d.PIN,
        "rank": RANK,
        "parent": read(d.TRACED)["sha256"],
        "compressed": read(f.marker(d.PACKED))["sha256"],
        "packed": d.packed(),
        "source": checksum(CPP),
        "executable": checksum(EXE),
        "quantizer": checksum(d.bits.c.w.LIB),
    }


def patch(k, index):
    return f.ROOT / (k + "." + str(index) + ".codes")


def optimize(k, idx, basis, outputs):
    stats = subprocess.check_output(
        [
            EXE,
            d.SOURCE,
            d.model(d.PACKED),
            basis,
            *outputs,
            str(SEED + idx),
            str(e.N),
            k,
        ],
        text=True,
    )
    counts, *scores = stats.splitlines()
    if any(p.stat().st_size != e.N * 1320 for p in outputs):
        raise ValueError("Truncated codes")
    return {
        "counts": list(map(int, counts.split())),
        "energy": [list(map(float, line.split())) for line in scores],
        "files": [checksum(p) for p in outputs],
    }


def validate(name, item):
    rows, n = item["counts"]
    start, after, control = item["energy"]
    if (
        name not in SIGNS
        or not 0 < rows <= e.N
        or not rows <= n <= 24 * rows
        or len(item["files"]) != 2
        or item["files"][0] == item["files"][1]
        or not all(
            len(a) == 3 and all(math.isfinite(v) and v >= 0 for v in a)
            for a in (start, after, control)
        )
        or not start[0] > after[0]
        or start[2] != 0
        or not after[2] > 0
        or not math.isclose(after[2], control[2], rel_tol=1e-8)
        or not 0 < item["fraction"] <= 1
    ):
        raise ValueError("Broken paired correction or control")


def records(file=f.FIT):
    doc = read(file)
    data = doc["data"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data["matrices"]) != set(SIGNS)
        or set(data["files"]) != set(d.FLOW)
    ):
        raise ValueError("Changed fit")
    for k, matrices in data["matrices"].items():
        if set(matrices) != set(KEYS):
            raise ValueError("Missing feed-forward matrix")
        for info in matrices.values():
            validate(k, info)
    parent = d.packed()
    seen = {parent["model"], *(x["model"] for x in e.records()["files"].values())}
    for k, info in data["files"].items():
        if (
            info["model"] in seen
            or info != {**parent, "model": info["model"]}
            or d.model(k).stat().st_size != parent["bytes"]
        ):
            raise ValueError("Duplicate or different size file")
        seen.add(info["model"])
    return data


def fit(wide):
    import numpy as np

    import rule_vote_wait as w

    sources = [
        np.memmap(p, mode="r", dtype="<f4", shape=(512, f.native.STRIDE // 4))
        for p in (d.TRACE, f.binary(d.PACKED))
    ]
    matrices = {k: {} for k in SIGNS}
    for i in range(26):
        scale = wide[f"blk.{i}.ffn_norm.weight"].data.ravel()
        parent, student = [
            (w.f.normalize(x[:, i * 6144 : i * 6144 + 3072]) * scale).astype("f")
            for x in sources
        ]
        basis, drift, fraction = bases(parent, student)
        for name, sign in SIGNS.items():
            dest = f.ROOT / f"basis-{name}-{i}.bin"
            with dest.open("wb") as stream:
                basis.tofile(stream)
                (sign * drift).astype("<f4").tofile(stream)
            for j, k in enumerate(d.bits.inputs(i)):
                # Only the primary fit needs its matched file for deployment.
                paths = [
                    patch(k, name),
                    patch(k, MATCHED) if name == PAIRED else f.ROOT / "unused.codes",
                ]
                result = optimize(k, 2 * i + j, dest, paths)
                if name != PAIRED:
                    paths[1].unlink()
                result.update(fraction=fraction, basis=checksum(dest))
                validate(name, result)
                matrices[name][k] = result
        print("Paired inputs", i + 1, "of 26", flush=True)
    return matrices


def deploy(gg, tables, matrices):
    out = {}
    for k in d.FLOW:
        kind = PAIRED if k == MATCHED else k
        role = int(k == MATCHED)

        def location(key, index, k=k, role=role):
            if index != role:
                raise ValueError("Unmatched matrix role")
            return patch(key, k)

        out[k] = e.deploy(
            gg,
            k,
            tables,
            matrices[kind],
            subset=dict.fromkeys(KEYS, role),
            patches=location,
        )
    return out


def run():
    import bit_tensors

    if f.FIT.exists():
        records()
        return
    build()
    cfg = config()

    def verify():
        if (
            config() != cfg
            or d.traced()["sha256"] != cfg["parent"]
            or f.checked(d.PACKED)["sha256"] != cfg["compressed"]
            or checksum(d.SOURCE) != d.WEIGHTS
            or checksum(d.model(d.PACKED)) != d.packed()["model"]
        ):
            raise ValueError("Unmatched sources")

    verify()
    gg = bit_tensors.library()
    parent, base = (
        {t.name: t for t in gg.GGUFReader(str(p)).tensors}
        for p in (d.SOURCE, d.model(d.PACKED))
    )
    mats = fit(parent)
    data = {"matrices": mats, "files": deploy(gg, base, mats)}
    verify()
    tmp = f.FIT.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(f.FIT)


def report():
    from followups import row

    if not f.FIT.is_file():
        return []
    data = records()
    size = data["files"][PAIRED]
    lines = [
        "### Can we compensate for changes to the compressed layer inputs?",
        "",
        f"We [fit 52 feed-forward matrices](ACTIVATIONS.md#can-the-compressed-layer-recover-the-output-the-parent-would-have-produced) on the first 512 histories. Each file has {size['parameters']:,} stored parameters and {size['bytes']:,} bytes. This table excludes the optional tool adapter.",
        "",
        "The last two columns sum squared projected error across matrices and divide by the initial sum for each objective. The local and reversed fits have different targets. Only the paired fit and its matched control share a target here. Behavioral comparisons use the exported files.",
        "",
        "| File | Changed codes | Squared weight displacement | Remaining projected error | Relocated steps on same target |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in SIGNS:
        mats = list(data["matrices"][name].values())
        start, after, control = (sum(x["energy"][i][0] for x in mats) for i in range(3))
        lines.append(
            row(
                name,
                f"{sum(x['counts'][1] for x in mats):,}",
                f"{sum(x['energy'][1][2] for x in mats):.6f}",
                f"{after / start:.4%}",
                f"{control / start:.4%}",
            )
        )
    lines.extend(
        [
            "",
            "Only the matched steps from flow-paired are deployed as flow-matched.",
            "",
        ]
    )
    return lines


if __name__ == "__main__":
    run()
