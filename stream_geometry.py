"""Measure effective LoRA matrix differences independent of the factor coordinates."""

import argparse
import math

import paired_stream as p
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

NAMES = ("common", "change", "both")


def marker(folded):
    return (p.native.STREAM_DONE if folded else p.DONE).with_name("geometry.json")


def product(left, right):
    """Frobenius inner product of two scaled BA updates using rank by rank matrices."""
    a, b = left
    c, d = right
    if (
        any(v.ndim != 2 for v in (a, b, c, d))
        or a.shape != c.shape
        or b.shape != d.shape
        or b.shape[1] != a.shape[0]
    ):
        raise ValueError("Different adapter shapes")
    return float(((b.T @ d) * (a @ c.T)).sum()) * (p.d.ALPHA / p.d.RANK) ** 2


def measure(adapters):
    if set(adapters) != set(NAMES):
        raise ValueError("Missing arm")
    result = []
    for bundle in zip(*(adapters[k] for k in NAMES), strict=True):
        converted = [(a.double(), b.double()) for a, b in bundle]
        result.append([[product(x, y) for y in converted] for x in converted])
    return result


def summarize(layers):
    g = [
        [math.fsum(layer[i][j] for layer in layers) for j in range(3)] for i in range(3)
    ]
    norms = [math.sqrt(g[i][i]) for i in range(3)]
    if min(norms) <= 0:
        raise ValueError("Degenerate update")

    def angle(i, j):
        return g[i][j] / (norms[i] * norms[j])

    residual = sum(g[i][i] for i in range(3)) + 2 * (g[0][1] - g[0][2] - g[1][2])
    return [*norms, angle(0, 2), angle(1, 2), math.sqrt(max(residual, 0)) / norms[2]]


def config(folded):
    return {
        "version": 1,
        "width": p.config(folded=folded)["width"],
        "weights": {
            k: v["sha256"] for k, v in p.checked(folded=folded)["edits"].items()
        },
        "scale": p.d.ALPHA / p.d.RANK,
    }


def run(folded):
    import torch

    torch.set_num_threads(2)
    cfg = config(folded)
    g = p.f.l.bridge.fold.base.tensors.library()
    path = p.native.path if folded else p.f.path
    edits = {
        k.split("-")[-1]: p.native.b.load_adapter(g, path(k), sha, cfg["width"], "cpu")
        for k, sha in cfg["weights"].items()
    }
    layers = measure(edits)
    if config(folded) != cfg:
        raise ValueError("Changed files")
    write(marker(folded), {"config": cfg, "layers": layers, "digest": digest(layers)})
    print(checked(folded))


def verified_layers(folded):
    doc = read(marker(folded))
    layers = doc["layers"]
    if (
        doc["config"] != config(folded)
        or doc["digest"] != digest(layers)
        or len(layers) != p.f.l.cut.f.N
    ):
        raise ValueError("Different weights")
    for matrix in layers:
        if len(matrix) != 3 or any(len(v) != 3 for v in matrix):
            raise ValueError("Bad inner product shape")
        for i in range(3):
            for j in range(3):
                v = matrix[i][j]
                if (
                    not math.isfinite(v)
                    or matrix[i][i] < 0
                    or not math.isclose(v, matrix[j][i], abs_tol=1e-10)
                    or v**2 > matrix[i][i] * matrix[j][j] * (1 + 1e-8)
                ):
                    raise ValueError("Bad inner product")
    return layers


def checked(folded):
    return summarize(verified_layers(folded))


def stability(layers):
    if len(layers) < 2:
        raise ValueError("At least two layers are needed")
    local = [summarize([v])[3:5] for v in layers]
    rest = [summarize(layers[:i] + layers[i + 1 :])[3:5] for i in range(len(layers))]
    a, b = zip(*rest, strict=True)
    return [sum(x > y for x, y in local), min(a), max(a), min(b), max(b)]


def job(folded):
    from campaign import Work

    name = "folded" if folded else "cut"
    return Work(
        "stream-geometry-" + name,
        marker(folded),
        ("./torch-run", "stream_geometry.py", name),
        (p.native.STREAM_DONE if folded else p.DONE,),
    )


def report():
    rows, controls = [], []
    for folded, label in ((False, "2.69B"), (True, "1.71B")):
        if marker(folded).is_file():
            layers = verified_layers(folded)
            rows.append(row(label, *(f"{v:.5f}" for v in summarize(layers))))
            count, *bounds = stability(layers)
            controls.append(row(label, count, *(f"{v:.5f}" for v in bounds)))
    if not rows:
        return []
    return [
        "### Are the three weight corrections different?",
        "",
        "Compare the effective output matrix changes reconstructed from the exported factors. Pool corresponding matrices over all 26 layers. The first three columns are Frobenius norms. The next two show cosine similarity to the full fit. The final column measures how far the sum of the separate fits falls from the full fit, divided by the full norm. Each fit uses its own earlier corrections and has a rank limit. Orthogonality of the two targets on a fixed sample does not imply that the fitted matrices will add.",
        "",
        "| Width | Average | Change | Full | Average cosine | Change cosine | Relative difference |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Count individual layers where the average fit has higher cosine similarity to the full fit. Then omit one layer at a time from the pooled calculation and report the range across all omissions. This checks sensitivity of the measurement to a dominant layer. Model weights and outputs are unchanged.",
        "",
        "| Width | Average closer /26 | Average min | Average max | Change min | Change max |",
        "|---|---:|---:|---:|---:|---:|",
        *controls,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("width", choices=("cut", "folded"))
    run(cli.parse_args().width == "folded")
