"""Remove leading rank-one components of the full repair for a weight-space diagnostic."""

import argparse
import itertools
import math

import stream_geometry as geom
import stream_transfer as transfer
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

p = geom.p
LABELS = {
    "cut": "2.69B file",
    "folded": "1.71B file",
    **{k: v + " BF16" for k, v in transfer.LABELS.items()},
}
COUNTS = (0, 1, 4)


def source(key):
    if key not in LABELS:
        raise ValueError("Unknown model")
    if key in transfer.SIZES:
        return transfer.marker(key)
    return geom.marker(key == "folded")


def marker(key):
    return transfer.ROOT / "components" / (key + ".json")


def load(key):
    import torch

    if key in transfer.SIZES:
        checked = transfer.checked(key)
        layers = checked["geometry"]
        pairs = {
            arm: torch.load(
                transfer.path(key, arm), weights_only=True, map_location="cpu"
            )
            for arm in geom.NAMES
        }
    else:
        folded = key == "folded"
        layers = geom.verified_layers(folded)
        cfg = geom.config(folded)
        g = p.f.l.bridge.fold.base.tensors.library()
        path = p.native.path if folded else p.f.path
        pairs = {
            k.split("-")[-1]: p.native.b.load_adapter(
                g, path(k), sha, cfg["width"], "cpu"
            )
            for k, sha in cfg["weights"].items()
        }
    return layers, pairs


def components(bundle):
    """Inner products with the full update's orthonormal rank-one matrices."""
    import torch

    a, b = bundle[-1]
    left, r = torch.linalg.qr(b, mode="reduced")
    right, s = torch.linalg.qr(a.T, mode="reduced")
    u, d, vh = torch.linalg.svd(r @ s.T, full_matrices=False)
    left, right = left @ u, right @ vh.T
    coeff = torch.stack([((left.T @ y) * (x @ right).T).sum(1) for x, y in bundle])
    if not torch.allclose(coeff[-1], d, rtol=1e-8, atol=1e-11):
        raise ValueError("Singular components failed reconstruction")
    return coeff * (p.d.ALPHA / p.d.RANK)


def measure(layers, pairs):
    import torch

    expected = torch.tensor(layers, dtype=torch.float64)
    if not torch.allclose(
        torch.tensor(geom.measure(pairs), dtype=torch.float64),
        expected,
        atol=1e-11,
        rtol=1e-9,
    ):
        raise ValueError("Different repair matrices")
    projections = torch.stack(
        [
            components([(x.double(), y.double()) for x, y in bundle])
            for bundle in zip(*(pairs[k] for k in geom.NAMES), strict=True)
        ]
    )
    if not torch.allclose(
        projections[:, -1, :].square().sum(1),
        expected[:, -1, -1],
        rtol=1e-9,
        atol=1e-11,
    ):
        raise ValueError("Inconsistent energy")
    out = []
    for n in COUNTS:
        c = projections[:, :, :n]
        remainder = expected - c @ c.transpose(1, 2)
        terms = remainder.tolist()
        mean, change = geom.summarize(terms)[3:5]
        wins = sum(
            geom.summarize([item])[3] > geom.summarize([item])[4] for item in terms
        )
        out.append(
            [
                n,
                1 - float(remainder[:, -1, -1].sum() / expected[:, -1, -1].sum()),
                mean,
                change,
                wins,
            ]
        )
    return out


def config(key):
    return {"source": digest(read(source(key))), "counts": list(COUNTS), "version": 1}


def checked(key):
    doc = read(marker(key))
    records = doc["rows"]
    if doc["config"] != config(key) or doc["digest"] != digest(records):
        raise ValueError("Stale component analysis")
    for i, (n, fraction, avg, change, wins) in enumerate(records):
        if (
            n != COUNTS[i]
            or not 0 <= fraction < 1
            or not -1 <= avg <= 1
            or not -1 <= change <= 1
            or not 0 <= wins <= depth(key)
        ):
            raise ValueError("Invalid deflation")
    if (
        len(records) != len(COUNTS)
        or records[0][1] != 0
        or any(a[1] > b[1] for a, b in itertools.pairwise(records))
    ):
        raise ValueError("Invalid spectrum")
    return records


def depth(key):
    return transfer.checkpoints.DEPTH.get(key, 26)


def run(key):
    cfg = config(key)
    rows = measure(*load(key))
    if cfg != config(key) or not all(math.isfinite(v) for r in rows for v in r):
        raise ValueError("Unstable calculation")
    write(marker(key), {"config": cfg, "rows": rows, "digest": digest(rows)})
    print(key, checked(key), flush=True)


def report():
    rows = []
    for key, label in LABELS.items():
        if not marker(key).exists():
            continue
        for n, fraction, avg, change, wins in checked(key):
            rows.append(
                row(
                    label,
                    n,
                    f"{fraction:.1%}",
                    f"{avg:.4f}",
                    f"{change:.4f}",
                    f"{wins}/{depth(key)}",
                )
            )
    if not rows:
        return []
    return [
        "### Does the alignment survive removing dominant components?",
        "",
        "This [matrix comparison](ACTIVATIONS.md#does-one-component-explain-the-similarity-of-the-repairs) uses only saved factors. In each layer, remove the same leading rank-one directions of the full fit from all three matrices. Removed shows the fraction of the full fit's pooled squared norm accounted for by those directions. Cosines compare each remaining correction with the remainder of the full fit. Layers counts where the average fit is closer. No deployed weights changed and no behavior can be inferred from this comparison alone.",
        "",
        "| Model | Components removed per layer | Removed | Average cosine | Change cosine | Layers |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+", choices=LABELS)
    for name in parser.parse_args().keys:
        run(name)
