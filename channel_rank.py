"""Compare sorting individual channels against keeping whole quantization groups."""

import second_width as s
from inquiry import write
from skills_probe import digest
from width_study import read

base, b = s.base, s.b
N = b.f.N
SEED = 738701
RIDGE = 0.05
SORTS = {
    "reply": "Sort by answer sensitivity",
    "energy": "Sort by activation energy",
    "draw": "Random permutation",
}
ARMS = {**SORTS, **{k: "Groups, " + v.lower() for k, v in s.RAW.items()}}
DONE = s.ROOT / "channel-order.json"


def settings():
    return {
        "version": 1,
        "study": s.spec(),
        "groups": read(s.DONE)["digest"],
        "seed": SEED,
        "ridge": RIDGE,
        "width": s.WIDTH,
    }


def orders(grads, powers, seed=SEED):
    import numpy as np

    if (
        grads.shape != powers.shape
        or grads.ndim != 3
        or not np.isfinite(grads).all()
        or not np.isfinite(powers).all()
        or powers.min() < 0
    ):
        raise ValueError("Invalid channel statistics")
    rms = np.square(grads, dtype=np.float64).mean(0)
    energy = powers.mean(0, dtype=np.float64)
    _, layers, width = grads.shape
    rng = np.random.default_rng(seed)
    return {
        "reply": np.argsort(-rms, kind="stable"),
        "energy": np.argsort(-energy, kind="stable"),
        "draw": np.stack([rng.permutation(width) for i in range(layers)]),
    }


def reorder(source, order):
    """Apply a full permutation and verify its inverse in every linked matrix."""
    import torch

    result = []
    for triple, ids in zip(source, order, strict=True):
        n = triple[0].shape[0]
        values, inverse = torch.sort(ids)
        if not torch.equal(values, torch.arange(n, device=ids.device)):
            raise ValueError("Invalid order")
        changed = []
        for x, axis in zip(triple, (0, 0, 1), strict=True):
            y = x.index_select(axis, ids)
            if not torch.equal(y.index_select(axis, inverse), x):
                raise ValueError("Channel inverse changed weights")
            changed.append(y)
        result.append(tuple(changed))
    return result


def check_sample(grads, indices):
    import numpy as np

    values = [
        np.square(grads[:, i, select.cpu().numpy()].sum(1, dtype=np.float64)).mean()
        for i, select in enumerate(indices)
    ]
    if not np.isfinite(values).all():
        raise ValueError("Invalid check predictions")
    return float(np.mean(values))


def run_at(engine, panels, original, baseline, new):
    try:
        base.core.restore(engine, new)
        out = base.logits(engine, panels)
        return {
            "difference": base.compare(out, baseline),
            "scores": base.measurements(out, panels),
        }
    finally:
        base.core.restore(engine, original)
        base.check_equal(baseline, base.logits(engine, panels))


def arrange(order, key):
    import torch

    if key in SORTS:
        ids = torch.as_tensor(order[key], device="cuda")
    else:
        keep = s.gather(read(s.DONE)["data"]["records"], key, "cuda")
        ids = []
        for x in keep:
            v = torch.arange(b.WIDTH, device=x.device)
            mask = torch.ones_like(v, dtype=torch.bool)
            mask[x] = False
            ids.append(torch.cat([x, v[mask]]))
        ids = torch.stack(ids)
    return ids


def test_arm(engine, panels, raw, grams, order, key, held, *, persist=None):
    import torch

    original = base.core.remember(engine)
    ids = arrange(order, key)
    arranged = reorder(original, ids)
    full = run_at(engine, panels, original, raw, arranged)
    keep, omitted = ids[:, : s.WIDTH], ids[:, s.WIDTH :]
    compact = [
        (x[: s.WIDTH].clone(), y[: s.WIDTH].clone(), z[:, : s.WIDTH].contiguous())
        for x, y, z in arranged
    ]
    del arranged
    simple = base.trial(engine, panels, keep, compact)
    if not simple["match"]["exact"]:
        raise ValueError("Direct removal did not match the mask")
    if (
        key in s.RAW
        and simple["physical"] != read(s.DONE)["data"]["models"][key]["physical"]
    ):
        raise ValueError("Different packed control")
    corrected = []
    for i, ((gate, up, _), keep_i, gram) in enumerate(
        zip(compact, keep, grams, strict=True)
    ):
        down = base.core.recover(original[i][2], gram, keep_i, RIDGE)
        if not torch.isfinite(down).all():
            raise ValueError("Nonfinite correction")
        corrected.append((gate, up, down))
    repaired = run_at(engine, panels, original, raw, corrected)
    if persist is not None:
        persist(key, ids, corrected)
    print(key, full["difference"], flush=True)
    return {
        "order": digest(ids.cpu().tolist()),
        "check": check_sample(held, omitted),
        "full": full,
        "simple": simple,
        "corrected": repaired,
    }


def run():
    import torch

    cfg = settings()
    for k in s.RAW:
        s.checked(k)
    with s.focus.deployed() as (engine, _g):
        panels = base.batches(engine.tok)
        with torch.no_grad():
            raw = base.logits(engine, panels)
            if base.measurements(raw, panels) != read(s.DONE)["data"]["base"]:
                raise ValueError("Source changed")
        fit, check = [
            [s.n.transfer.encode(engine.tok, x) for x in group]
            for group in s.calibration()
        ]
        grams = [torch.zeros(b.WIDTH, b.WIDTH, device="cuda") for _ in range(N)]
        order = orders(*s.measure(engine, fit, block=1, grams=grams))
        held = s.measure(engine, check, block=1)[0]
        with torch.no_grad():
            base.check_equal(raw, base.logits(engine, panels))
            results = {
                k: test_arm(engine, panels, raw, grams, order, k, held) for k in ARMS
            }
    write(DONE, {"config": cfg, "results": results, "digest": digest(results)})


def checked():
    data = read(DONE)
    results = data["results"]
    if (
        data["config"] != settings()
        or set(results) != set(ARMS)
        or data["digest"] != digest(results)
        or len({r["order"] for r in results.values()}) != len(ARMS)
        or not all(r["simple"]["match"]["exact"] for r in results.values())
    ):
        raise ValueError("Changed channel experiment")
    return results


def job():
    from campaign import Work

    return Work(
        "second-width-rank", DONE, ("./torch-run", "channel_rank.py"), (s.DONE,)
    )


def report():
    from followups import row

    if not DONE.exists():
        return []
    table = []
    for k, result in checked().items():

        def totals(data):
            return [
                sum(v[metric] for v in data.values())
                for metric in ("joint", "exact", "sets")
            ]

        table.append(
            row(
                ARMS[k],
                f"{result['check']:.5f}",
                result["full"]["difference"]["different"],
                *totals(result["full"]["scores"]),
                *totals(result["simple"]["physical"]),
                *totals(result["corrected"]["scores"]),
            )
        )
    return [
        "## Does sorting individual channels protect the computation?",
        "",
        "The [channel experiment](ACTIVATIONS.md#can-individual-channels-replace-whole-groups) starts from identical decoded weights. First permute all 6,144 channels and verify the inverse. Then keep only the first 3,584 and check against a temporary intervention. Finally refit the output projection to approximate the removed contributions. Each stage is undone and checked. All measurements here use in-memory weights before encoding them for deployment.",
        "",
        "Check is the predicted squared change in answer log odds on a separate sample from training, averaged over layers. Flips count changes in the leading token after sorting alone. For each stage count correct lookup pairs out of 24, rule tokens out of 72 and six-token sets out of twelve.",
        "",
        "| Order | Check | Flips /120 | Sorted lookup | Rules | Sets | Narrow lookup | Rules | Sets | Refit lookup | Rules | Sets |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]


if __name__ == "__main__":
    if not DONE.is_file():
        run()
    checked()
