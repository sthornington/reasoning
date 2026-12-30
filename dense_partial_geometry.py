"""Compare effective low-rank updates with the independent native decisions."""

import math
from itertools import combinations
from pathlib import Path

import dense_partial_trial as old
from binding_portable import checksum
from followups import row
from width_study import read

z, t = old.z, old.t
DONE = z.ROOT / "geometry.json"
TITLE = "### How much did changing the donor change the weights?"


def names():
    return [a for a in z.ARMS[1:] if a in read(z.READY)["data"]["files"]]


def config():
    return {
        "code": checksum(Path(__file__)),
        "sources": [checksum(Path(a.__file__)) for a in (z, z.r, old)],
        "fit": read(z.READY)["digest"],
        "start": t.lock()["data"]["student"]["adapter"],
        "records": {a: read(old.marker(a))["digest"] for a in names()},
        "teacher": read(t.TEACHER)["digest"],
    }


def gram(pairs):
    """Inner products of 2 B_i A_i, without instantiating dense matrices."""
    import torch

    n = len(pairs)
    r = pairs[0][0].shape[0]
    a = torch.cat([p[0].double() for p in pairs])
    b = torch.cat([p[1].double() for p in pairs], dim=1)
    return 4 * ((a @ a.T) * (b.T @ b)).view(n, r, n, r).sum((1, 3))


def updates(raw):
    return (raw - raw[:, :1, :] - raw[:, :, :1] + raw[:, :1, :1])[:, 1:, 1:]


def compare(outputs, gold):
    if len(gold) != 128 or any(len(v) != 128 for v in outputs):
        raise ValueError("Incomplete withheld set")
    same = both = left = right = 0
    for x, y, ok in zip(*outputs, gold, strict=True):
        same += int(x[0] and y[0] and x[1] == y[1])
        if ok:
            both += int(x[2] and y[2])
            left += int(x[2] and not y[2])
            right += int(y[2] and not x[2])
    return [same, both, left, right]


def replies(arm, panel):
    _, hits, data = old.checked(arm, panel)
    if any(data[old.b.CHANGED]["divergence"]):
        raise ValueError("Changed path")
    return [
        (r["done"], r["pred"].casefold(), ok)
        for r, ok in zip(data[old.b.FIRST]["rows"], hits, strict=True)
    ][t.N :]


def checked(path=DONE):
    record = t.c.load(path, config())
    if [r[:2] for r in record] != [list(p) for p in combinations(names(), 2)]:
        raise ValueError("Incomplete file comparison")
    for a, b, norm, second, cosine, gap, axes, same, both, left, right in record:
        if not (
            0 < norm < math.inf
            and 0 < second < math.inf
            and -1.000001 <= cosine <= 1.000001
            and 0 <= gap < math.inf
            and 0 <= axes <= 1.00001
            and 0 <= same <= 128
            and min(both, left, right) >= 0
            and both + left + right <= 128
            and math.isclose(
                (norm * gap) ** 2,
                norm**2 + second**2 - 2 * norm * second * cosine,
                abs_tol=1e-8,
            )
        ):
            raise ValueError("Invalid distance or outcome")
    return record


def run():
    import torch

    import bit_tensors

    if DONE.exists():
        return checked()
    cfg = config()
    z.fitted()
    if checksum(z.adapter(z.START)) != cfg["start"]:
        raise ValueError("Different origin")
    gg = bit_tensors.library()
    arms = names()
    shape = {"widths": [t.b.t.a.sizes(t.K)] * 26}
    params = [
        z.r.factors(gg, z.adapter(name), shape, device="cpu")
        for name in [z.START, *arms]
    ]
    weights = updates(
        torch.stack([gram(layer) for layer in zip(*params, strict=True)])
    ).sum(0)
    lengths = weights.diag().sqrt()
    bases = [
        torch.load(z.basis(a), map_location="cpu", weights_only=True) for a in arms
    ]
    for basis in bases:
        z.validate_basis(basis)
    panel = t.study()
    teacher = t.teacher(panel)[t.N :]
    predictions = [replies(a, panel) for a in arms]
    result = []
    for i, j in combinations(range(len(arms)), 2):
        x, y = lengths[i].item(), lengths[j].item()
        inner = weights[i, j].item()
        gap = math.sqrt(x * x + y * y - 2 * inner) / x
        alignment = (
            bases[i].double().T @ bases[j].double()
        ).square().sum().item() / t.RANK
        result.append(
            [
                arms[i],
                arms[j],
                x,
                y,
                inner / (x * y),
                gap,
                alignment,
                *compare((predictions[i], predictions[j]), teacher),
            ]
        )
    t.c.save(DONE, cfg, result, checked)
    print("Verified weight comparisons", len(result), flush=True)


def job():
    from campaign import Work

    return Work(
        "partial-geometry",
        DONE,
        ("./torch-run", "dense_partial_geometry.py"),
        (
            z.READY,
            t.TEACHER,
            *(old.marker(a) for a in (names() if z.READY.exists() else z.ARMS[1:4])),
        ),
    )


def report():
    if not DONE.exists():
        return []
    return [
        TITLE,
        "",
        "For each saved file subtract Dual's effective adapter weights at all 16 blocks. Compute the inner products of the resulting changes using both low-rank factors and the deployed scale. The two norms are Frobenius norms. Gap is the distance between changes divided by the first norm. Subspace overlap is the mean squared cosine of the eight principal angles between the training subspaces. Those subspaces are absent at deployment.",
        "",
        "Same counts identical completed answers on the 128 withheld deduction questions, including wrong answers. The last three columns compare correct answers among the teacher's successes. All original paths repeated after shuffling. This is an exploratory check after seeing the catalog results.",
        "",
        "| First | Second | Norm 1 | Norm 2 | Cosine | Gap | Subspace overlap | Same | Both | First only | Second only |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(row(*r[:2], *(f"{v:.4f}" for v in r[2:7]), *r[7:]) for r in checked()),
        "",
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
