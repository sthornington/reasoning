"""Can a shared answer signal guide a physical cut of the repaired feed-forward block?"""

import digit_center
import digit_export as h
from inquiry import write
from skills_probe import digest
from width_study import read

a, c, f, b, s = h.a, h.c, h.f, h.b, h.s
g = digit_center.g
DONE = f.ROOT / "sorted.json"
SEEDS = (532491, 532492)
PIN = "3c5c808bebb8bf25873ce06b85ad94d7985211c452c5cdd51cf76ba6e28e13ab"
ARMS = ("shared", "matched", "energy", "random")
RIDGE = 0.10
BIN = 24


def panel():
    rows = f.cases(f.SEEDS[:2] + SEEDS)
    f.d.check_overlap(
        f.d.panel()
        + f.cases()
        + c.prompts()[400:]
        + a.panel()[400:]
        + c.prompts(True)[400:]
        + rows[400:]
    )
    f.verify(rows)
    return rows


def config():
    return {
        "version": 1,
        "layer": a.I,
        "keep": h.SMALL,
        "original": h.WIDE,
        "bin": BIN,
        "ridge": RIDGE,
        "cases": digest(panel()),
        "tokens": PIN,
        "center": digest(digit_center.checked()),
        "fit": digest(a.checked(True)),
        "source": f.config()["model"],
    }


def orderings(x, labels, scale, keep=h.SMALL):
    """Score the covariance between two task-specific class patterns at opposite depths."""
    import torch

    n = x.shape[1]
    if (
        x.shape[0] != 400
        or labels.shape != (400,)
        or scale.shape != (n,)
        or not 0 < keep < n
        or n % BIN
        or not torch.isfinite(x).all()
        or not torch.isfinite(scale).all()
        or (scale < 0).any()
    ):
        raise ValueError("Invalid calibration")
    x = x.cpu().double()
    labels = labels.cpu()
    signatures = []
    for block, y in zip(x.split(100), labels.split(100), strict=True):
        m = g.classes(y).T @ block / 10
        signatures.append(m - m.mean(0))
    shared = (
        sum((signatures[i] * signatures[i ^ 3]).mean(0) for i in (0, 1))
        * scale.cpu().double()
        / 2
    )
    energy = x.square().mean(0)
    high = torch.argsort(shared, descending=True, stable=True)
    active = torch.argsort(energy, descending=True, stable=True)
    rng = torch.Generator().manual_seed(SEEDS[0])
    # A random permutation within each energy bin, preserving its count exactly.
    permuted = torch.empty_like(high)
    for ids in active.split(BIN):
        permuted[ids] = ids[torch.randperm(BIN, generator=rng)]
    return {
        "shared": high,
        "matched": permuted[high],
        "energy": active,
        "random": torch.randperm(n, generator=rng),
    }


def gather(weights, adapter, ids):
    gate, up, down = weights
    left, right = adapter
    if (
        ids.ndim != 1
        or not len(ids)
        or len(ids.unique()) != len(ids)
        or int(ids.min()) < 0
        or int(ids.max()) >= len(gate)
        or len(gate) != len(up)
        or len(gate) != down.shape[1]
        or len(gate) != left.shape[1]
    ):
        raise ValueError("Unlinked channel permutation")
    return (gate[ids], up[ids], down[:, ids].contiguous()), (
        left[:, ids].contiguous(),
        right,
    )


def compensate(x, removed):
    import torch

    if len(x) != len(removed) or x.ndim != 2 or removed.ndim != 2:
        raise ValueError("Unmatched examples")
    x = x.float()
    gram = x @ x.T
    lam = RIDGE * gram.diagonal().mean()
    if not torch.isfinite(lam) or lam <= 0:
        raise ValueError("No retained response")
    gram.diagonal().add_(lam)
    update = (torch.linalg.solve(gram, removed.float()).T @ x).contiguous()
    if not torch.isfinite(update).all():
        raise ValueError("Bad solution")
    return update


def effective(weights, adapter):
    return weights[2].float() + (s.d.ALPHA / s.d.RANK) * (
        adapter[1].float() @ adapter[0].float()
    )


def run():
    import torch

    cfg = config()
    questions = panel()
    parent = cfg["source"]
    with torch.no_grad(), s.card_focus.deployed(s.n.SOURCE) as (engine, lib):
        rows = f.material(engine.tok, questions)
        if digest(rows) != PIN:
            raise ValueError("Changed input tokens")
        wide = c.retain(engine)[a.I]
        donor = b.donor(lib)
        with s.d.install(engine, donor):
            y, _, _ = a.states(engine, rows[:400])
        pair = donor[a.I]
    del engine, donor
    torch.cuda.empty_cache()
    data = {"scores": {}, "selection": {}}
    core = b.fold.base.core
    with torch.no_grad(), b.narrow(parent["origin"]) as (engine, lib):
        if rows != f.material(engine.tok, questions):
            raise ValueError("Changed recipient")
        orig = b.load_adapter(lib, a.r.n.path(a.r.PARENT), parent["parent"], h.SMALL)
        with s.d.install(engine, orig):
            x, anchors, _ = a.states(engine, rows[:400])
            before = c.decisions(engine, rows[400:])
        data["scores"]["small"] = before
        layer = core.layers_of(engine)[a.I]
        narrow = c.retain(engine)[a.I]
        fixed = a.fold(wide, a.correction(x, y, anchors))
        calibration = torch.cat([x, anchors])
        features = c.components(calibration, fixed, layer.mlp.act_fn)["product"].float()
        w = effective(fixed, pair)
        labels = torch.tensor([t for _, t in f.labels(questions[:400])])
        orders = orderings(features[:400], labels, w.square().sum(0))
        active = list(orig)

        def test(key, tensors, adapter):
            core.assign(layer, tensors)
            active[a.I] = adapter
            with s.d.install(engine, active):
                data["scores"][key] = c.decisions(engine, rows[400:])
            print(key, data["scores"][key]["full"], flush=True)

        try:
            test("wide", fixed, pair)
            for k, order in orders.items():
                ids = order.to(w.device)
                keep = ids[: h.SMALL]
                drop = ids[h.SMALL :]
                if k == "shared":
                    # Check the exact full-width identity in float64, separately
                    # from BF16 inference where reduction order can change ties.
                    both, permuted = gather(fixed, pair, ids)
                    reordered = c.components(calibration, both, layer.mlp.act_fn)
                    torch.testing.assert_close(
                        reordered["product"].float(),
                        features[:, ids],
                        atol=1e-6,
                        rtol=1e-5,
                    )
                    torch.testing.assert_close(
                        effective(both, permuted), w[:, ids], atol=2e-6, rtol=2e-5
                    )
                    torch.testing.assert_close(
                        features[:16].double() @ w.double().T,
                        features[:16, ids].double() @ w[:, ids].double().T,
                        rtol=1e-8,
                        atol=1e-9,
                    )
                    test("sorted", both, permuted)
                selected, adapter = gather(fixed, pair, keep)
                test(k, selected, adapter)
                residual = features[:, drop] @ w[:, drop].T
                update = compensate(features[:, keep], residual)
                corrected = (
                    *selected[:2],
                    (selected[2].float() + update).to(selected[2]),
                )
                data["selection"][k] = {
                    "ids": digest(keep.tolist()),
                    "energy": float(
                        features[:400, keep].square().sum()
                        / features[:400].square().sum()
                    ),
                    "common": len(
                        set(keep.tolist()) & set(orders["shared"][: h.SMALL].tolist())
                    ),
                }
                test(k + "-fit", corrected, adapter)
        finally:
            core.assign(layer, narrow)
        with s.d.install(engine, orig):
            if c.decisions(engine, rows[400:]) != before:
                raise ValueError("Failed rollback")
    if config() != cfg:
        raise ValueError("Changed parent")
    validate(data)
    write(DONE, {"config": cfg, "digest": digest(data), "data": data})


def validate(data):
    if set(data["scores"]) != {
        "small",
        "wide",
        "sorted",
        *ARMS,
        *(k + "-fit" for k in ARMS),
    } or set(data["selection"]) != set(ARMS):
        raise ValueError("Missing interventions")
    for rec in data["scores"].values():
        a.validate_score(rec)
    for k, item in data["selection"].items():
        if (
            not 0 <= item["energy"] <= 1
            or not 0 <= item["common"] <= h.SMALL
            or (k == "shared" and item["common"] != h.SMALL)
            or len(item["ids"]) != 64
        ):
            raise ValueError("Invalid channel set")


def checked():
    doc = read(DONE)
    if config() != doc["config"] or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed channel run")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "sort-digit-block",
        DONE,
        ("./torch-run", "digit_sort.py"),
        (digit_center.DONE, a.REPEAT),
    )


def report():
    from digit_report import totals
    from followups import row

    if not DONE.exists():
        return []
    data = checked()
    labels = {
        "small": "Original small",
        "wide": "Fitted wide",
        "sorted": "Fitted wide, reordered",
        "shared": "Shared answer",
        "matched": "Activity matched",
        "energy": "Highest activity",
        "random": "Random",
    }
    lines = [
        "## Which sorted channels preserve the block's behavior?",
        "",
        "The [layer 21 test](ACTIVATIONS.md#can-we-reduce-the-fitted-block-back-to-2048-channels) uses 400 new questions with a reference calculation and earlier digits. All changes affect every position. Reordering alone preserves all 6,144 channels, subject to numerical rounding. Each cut leaves 2,048. The original small and all cuts have the same parameter count. These are in-memory measurements.",
        "",
        "Shared ranks by how consistently each channel responds to the same answer across tasks, weighted by its outgoing projection. Matched preserves the number of selected channels per activity bin. Activity shows the fraction of squared activation retained on training prefixes. Common counts channels also chosen by the shared ranking. Refitting adjusts the remaining output weights using all training positions in the fit. The last columns use 200 examples per operation.",
        "",
        "| Selection | Refit | Width | Activity | Common | Correct /400 | Pairs /200 | Subtract | Add |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, name in labels.items():
        info = data["selection"].get(k)
        for mode in ("", "-fit") if info else ("",):
            full = data["scores"][k + mode]["full"]
            lines.append(
                row(
                    name,
                    "Yes" if mode else "No",
                    f"{h.WIDE if k in ('wide', 'sorted') else h.SMALL:,}",
                    f"{info['energy']:.1%}" if info else "–",
                    info["common"] if info else "–",
                    *totals(full),
                    *(sum(x[0] for x in full[j::2]) for j in (0, 1)),
                )
            )
    return [*lines, ""]


if __name__ == "__main__":
    run()
