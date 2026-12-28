"""Compare effective down-projection edits after packed scale rounding."""

import argparse
import math

import writer_distill as w
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read


def marker(n):
    return w.marker(n).with_name(f"writer-geometry-{n}.json")


def config(n):
    return {
        "protocol": 1,
        "files": {k: w.t.checked(k)["sha256"] for k in (w.pg.base(n), *w.keys(n))},
    }


def gram(g, arr, kind):
    import numpy as np

    parts = [a.reshape(-1, 110) for a in arr]
    base = parts[0]
    if len(parts) not in (4, 7) or any(
        not np.array_equal(base[:, :108], a[:, :108]) for a in parts[1:]
    ):
        raise ValueError("Different codes")
    scales = np.stack([a[:, 108:].view("<f2").flatten() for a in parts]).astype("f8")
    shifts = scales[1:] - scales[0]
    result = np.zeros((len(shifts), len(shifts)), dtype="f8")
    for i in range(0, len(base), 4096):
        raw = base[i : i + 4096].copy()
        raw[:, 108:].view("<f2")[:] = 1
        codes = g.dequantize(raw, kind).astype("f8")
        energy = (codes * codes).sum(1)
        x = shifts[:, i : i + len(raw)]
        result += (x * energy) @ x.T
    return result.tolist()


def similarity(matrix, i, j):
    return matrix[i][j] / math.sqrt(matrix[i][i] * matrix[j][j])


def summarize(layers):
    total = [[math.fsum(v[i][j] for v in layers) for j in range(3)] for i in range(3)]
    return [
        [
            similarity(total, 0, k),
            math.sqrt(
                max(0, total[0][0] + total[k][k] - 2 * total[0][k]) / total[0][0]
            ),
        ]
        for k in (1, 2)
    ]


def checked(n):
    doc = read(marker(n))
    rows = doc["layers"]
    if (
        doc["config"] != config(n)
        or doc["digest"] != digest(rows)
        or len(rows) != w.t.b.f.N
    ):
        raise ValueError("Changed writer geometry")
    for data in rows:
        if len(data) != 3 or any(len(x) != 3 for x in data):
            raise ValueError("Invalid inner products")
        for i in range(3):
            for j in range(3):
                if (
                    not 0 < data[i][i] < math.inf
                    or not math.isclose(data[i][j], data[j][i], abs_tol=1e-10)
                    or not abs(similarity(data, i, j)) <= 1.0000001
                ):
                    raise ValueError("Invalid geometry")
    return summarize(rows), sum(similarity(v, 0, 1) > similarity(v, 0, 2) for v in rows)


def measure(cfg):
    import bit_tensors

    g = bit_tensors.library()
    books = []
    for key, sha in cfg["files"].items():
        path = w.t.path(key)
        if w.checksum(path) != sha:
            raise ValueError("File changed")
        books.append({v.name: v for v in g.GGUFReader(str(path)).tensors})
    layers = []
    for i in range(w.t.b.f.N):
        key = w.t.b.f.o.names(i)[-1]
        tensors = [b[key] for b in books]
        if any(int(v.tensor_type) != w.t.b.f.Q3 for v in tensors):
            raise ValueError("Unexpected projection")
        layers.append(gram(g, [v.data for v in tensors], tensors[0].tensor_type))
    return layers


def run(n):
    cfg = config(n)
    layers = measure(cfg)
    write(marker(n), {"config": cfg, "layers": layers, "digest": digest(layers)})
    print(n, checked(n))


def job(n):
    from campaign import Work

    return Work(
        f"writer-geometry-{n}",
        marker(n),
        ("./torch-run", "writer_geometry.py", str(n)),
        (w.marker(n),),
    )


def report():
    table = []
    for n, size in w.t.WIDTHS.items():
        if marker(n).exists():
            (other, small), wins = checked(n)
            table.append(
                row(
                    size,
                    f"{other[0]:.4f}",
                    f"{100 * other[1]:.1f}%",
                    f"{small[0]:.4f}",
                    f"{100 * small[1]:.1f}%",
                    wins,
                )
            )
    if not table:
        return []
    return [
        "### Do two teachers produce the same weight changes?",
        "",
        "Compare each effective down-projection edit with the aligned 14B edit after rounding and export. Each cosine measures agreement in direction. Distance gives the norm of the difference as a percentage of the aligned change. The last column counts layers where switching the premise produced a higher cosine than switching to the 3B teacher. This is an exploratory comparison of weight changes.",
        "",
        "| File | Other premise cosine | Distance | 3B cosine | Distance | Other premise closer /26 |",
        "|---|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("n", type=int, choices=w.t.WIDTHS)
    run(cli.parse_args().n)
