"""Compare a calculation repair with matched changes to actual LoRA weights."""

import math

import card_order_cut as cut
import work_delta as delta
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

f, l = delta.f, cut.l
SEED = 412973
PARENTS = {"intact": delta.w.PARENT, "cut": "return-mapped"}
TARGETS = {"intact": "delta-intact-full", "cut": "work-cut-full"}
DONE = f.ROOT / "orientation" / "complete.json"


def config():
    info = l.config()
    return {
        "version": 1,
        "seed": SEED,
        "models": [info["model"], info["donor"]],
        "plan": info["lineage"],
        "files": {
            k: f.info(k)["sha256"] for k in (*PARENTS.values(), TARGETS["intact"])
        },
        "arms": list(f.ORIENT),
    }


def rotate_group(a, d, gen):
    """Retain the projection on a, rotate the residual away from a and d."""
    import torch

    if a.ndim != 2 or a.shape != d.shape or a.shape[1] < 3 * a.shape[0]:
        raise ValueError("Insufficient space to rotate")
    # Use the actual row span even for deleted blocks full of zeros.
    u, s, _ = torch.linalg.svd(a.T, full_matrices=False)
    q = u[:, s > 1e-12 * s.max()]
    parallel = (d @ q) @ q.T
    res = d - parallel
    old, factors = torch.linalg.qr(res.T, mode="reduced")
    extra = torch.randn(old.shape, dtype=d.dtype, generator=gen)
    # QR completes a new frame orthogonal to both sets, even for dependent rows.
    frame = torch.linalg.qr(torch.cat((q, old, extra), dim=1), mode="reduced").Q
    return parallel + factors.T @ frame[:, -len(d) :].T


def rotate(a, d, ids, gen):
    import torch

    if (
        ids.ndim != 1
        or ids.dtype != torch.long
        or not len(ids)
        or len(ids.unique()) != len(ids)
        or ids.min() < 0
        or ids.max() >= a.shape[1]
    ):
        raise ValueError("Invalid gather")
    mask = torch.zeros(a.shape[1], dtype=torch.bool)
    mask[ids] = True
    out = torch.empty_like(d)
    for group in (mask, ~mask):
        out[:, group] = rotate_group(a[:, group], d[:, group], gen)
    return out


def energy(a, b):
    """Squared Frobenius norm of b @ a without materializing the product."""
    return ((b.T @ b) * (a @ a.T)).sum().item()


def attenuate(a, change, b):
    before = energy(a, b)
    step = energy(change, b)
    if not 0 < step < before:
        raise ValueError("No matched reduction")
    return a * (1 - math.sqrt(step / before))


def metrics(a, d, y, b, rotation):
    """Compare the actual half-precision file to the intended control."""
    import torch

    change = y - a
    step = energy(d, b)
    ratio = math.sqrt(energy(change, b) / step)
    gram = d @ d.T
    err = float((gram - change @ change.T).norm() / gram.norm())
    cross = float((a @ (d - change).T).norm() / (a.norm() * d.norm()))
    # Projected change is preserved, other components should be orthogonal.
    if not abs(ratio - 1) < 0.001 or (rotation and not max(err, cross) < 0.002):
        raise ValueError("Control changed magnitude or geometry")
    cos = float(((b.T @ b) * (d @ change.T)).sum() / (step * ratio))
    if not torch.isfinite(y).all() or not -1.000001 <= cos <= 1.000001:
        raise ValueError("Invalid control")
    return [abs(ratio - 1), err, cross, cos, step, energy(a, b), energy(y, b)]


def compare(source, target, narrow, indices):
    import torch

    edits = {k: [] for k in f.ORIENT}
    stats = {k: [] for k in (*f.ORIENT, TARGETS["intact"])}
    gen = torch.Generator().manual_seed(SEED)
    for (x, out), (t, v), (p, w), ids in zip(
        source, target, narrow, indices, strict=True
    ):
        if (
            not torch.equal(out, v)
            or not torch.equal(out, w)
            or not torch.equal(x[:, ids], p)
            or t.shape != x.shape
        ):
            raise ValueError("Changed output or mismatched parent")
        a, d, b = x.double(), t.double() - x.double(), out.double()
        alt = (a + rotate(a, d, ids, gen)).to(x)
        for kind, sel in (("intact", slice(None)), ("cut", ids)):
            base, change = a[:, sel], d[:, sel]
            values = {
                TARGETS[kind]: t[:, sel],
                f"work-{kind}-rotate": alt[:, sel],
                f"work-{kind}-scale": attenuate(base, change, b).to(x),
            }
            for k, value in values.items():
                if k in edits:
                    edits[k].append((value.contiguous(), out))
                stats[k].append(
                    metrics(base, change, value.double(), b, k.endswith("rotate"))
                )
    return edits, stats


def run():
    import torch

    torch.set_num_threads(2)
    cfg = config()
    DONE.parent.mkdir(parents=True, exist_ok=True)
    g = l.bridge.fold.base.tensors.library()
    l.check_parents(g, l.config())

    def load(k, sha):
        width = l.WIDTH if f.family(k) == "intact" else l.cut.WIDTH
        return l.bridge.load_adapter(g, f.path(k), sha, width, "cpu")

    source, narrow, target = (
        load(k, cfg["files"][k])
        for k in (PARENTS["intact"], PARENTS["cut"], TARGETS["intact"])
    )
    edits, stats = compare(
        source, target, narrow, [l.indices(i) for i in range(l.cut.f.N)]
    )
    data = {"edits": {}, "stats": stats}
    for k, pairs in edits.items():
        path = f.path(k)
        f.s.d.export(g, path, pairs)
        sha = checksum(path)
        restored = load(k, sha)
        if any(
            not torch.equal(x, y)
            for pair, replay in zip(pairs, restored, strict=True)
            for x, y in zip(pair, replay, strict=True)
        ):
            raise ValueError("Reload changed factors")
        data["edits"][k] = {"sha256": sha, "bytes": path.stat().st_size}
        print(k, summary(stats[k]), flush=True)
    if config() != cfg:
        raise ValueError("Stale sources")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def summary(stats):
    size, gram, cross, cos, step, before, after = zip(*stats, strict=True)
    return [
        math.sqrt(sum(step) / sum(before)),
        math.sqrt(sum(after) / sum(before)),
        max(size),
        max(gram),
        max(cross),
        sum(x * y for x, y in zip(cos, step, strict=True)) / sum(step),
    ]


def validate(data):
    edits, stats = data["edits"], data["stats"]
    if set(edits) != set(f.ORIENT) or set(stats) != {*edits, TARGETS["intact"]}:
        raise ValueError("Incomplete controls")
    if len({v["sha256"] for v in edits.values()}) != len(edits):
        raise ValueError("Identical controls")
    for k, rec in edits.items():
        parent = f.path(PARENTS[f.family(k)])
        if (
            rec["sha256"] != checksum(f.path(k))
            or rec["bytes"] != f.path(k).stat().st_size
            or rec["bytes"] != parent.stat().st_size
        ):
            raise ValueError("Invalid deployment")
    for k, rows in stats.items():
        if len(rows) != l.cut.f.N or any(
            len(r) != 7 or not all(map(math.isfinite, r)) for r in rows
        ):
            raise ValueError("Missing layer")
        _, _, err, gram, cross, _ = summary(rows)
        if err >= 0.001 or (k.endswith("rotate") and max(gram, cross) >= 0.002):
            raise ValueError("Geometry mismatch")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Stale comparison")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "work-orientation",
        DONE,
        ("./torch-run", "work_orientation.py"),
        (delta.DONE, cut.DONE),
    )


def report():
    if not DONE.exists():
        return []
    data = checked()
    info = l.config()
    lines = [
        "### Can the same size change test a different direction?",
        "",
        "We [changed the input factors](ACTIVATIONS.md#does-the-recovery-depend-on-the-direction-of-the-weight-change) of one rank-eight adapter. Each comparison starts from the same original at its width. At 2.69B we removed the same channels from the original, repaired and rotated files. The scalar control reduces each layer separately. Every file retains the same output factors. Deployment bytes include the adapter and base.",
        "",
        "Step measures the Frobenius norm of the effective weight change relative to the original adapter. Remaining measures the edited adapter norm on the same scale. The adapter matrix includes both factors. Max error compares step lengths within each layer after rounding. Cosine compares changes to the targeted change, averaged across layers with weights proportional to squared step length.",
        "",
        "| File | Deployment bytes | Step | Remaining | Max error | Cosine |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in (TARGETS["intact"], *f.ORIENT):
        step, magnitude, err, _, _, cos = summary(data["stats"][k])
        total = info["base_bytes"] + f.path(k).stat().st_size
        if f.family(k) == "cut":
            total -= l.cut.BYTES
        lines.append(
            row(
                f.FILES[k],
                f"{total:,}",
                f"{step:.2%}",
                f"{magnitude:.2%}",
                f"{err:.4%}",
                f"{cos:.3f}",
            )
        )
    return [*lines, ""]


if __name__ == "__main__":
    run()
