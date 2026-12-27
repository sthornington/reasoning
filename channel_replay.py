"""Record the exact order and output matrices tested in a second, independent run."""

import channel_rank as r
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, b, base = r.s, r.b, r.base
ROOT = s.ROOT / "ranked-replay"
DONE = ROOT / "checked.json"


def spec():
    return {"experiment": r.settings(), "first": read(r.DONE)["digest"], "version": 1}


def location(k):
    if k not in r.ARMS:
        raise ValueError("Unknown ordering")
    return ROOT / (k + ".pt")


def compare(first, second, keep):
    import torch

    if first.ndim != 2 or first.shape != second.shape or not 0 < keep < first.shape[1]:
        raise ValueError("Incompatible order")
    positions = torch.arange(first.shape[1], device=first.device).expand_as(first)
    if not all(
        torch.equal(order.sort(1).values, positions) for order in (first, second)
    ):
        raise ValueError("Invalid permutation")
    inverse = torch.empty_like(first).scatter_(1, first, positions)
    delta = inverse.gather(1, second) - positions
    return {
        "changed": int(delta.count_nonzero()),
        "distance": int(delta.abs().max()),
        "lost": int((inverse.gather(1, second[:, :keep]) >= keep).sum()),
        "total": len(first) * keep,
    }


def persist(key, ids, corrected):
    import torch

    path = location(key)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"ids": ids.cpu(), "weights": [v.cpu().contiguous() for _, _, v in corrected]},
        tmp,
    )
    tmp.replace(path)
    return checksum(path)


def frozen(key, record, device):
    import torch

    path = location(key)
    if checksum(path) != record["sha256"]:
        raise ValueError("Different saved intervention")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    ids = payload["ids"]
    weights = payload["weights"]
    if (
        ids.shape != (b.f.N, b.WIDTH)
        or ids.dtype != torch.long
        or digest(ids.tolist()) != record["trial"]["order"]
        or len(weights) != b.f.N
        or any(
            t.shape != (b.f.HIDDEN, s.WIDTH) or t.dtype != torch.bfloat16
            for t in weights
        )
    ):
        raise ValueError("Mismatched order or fitted matrices")
    return ids.to(device), [t.to(device) for t in weights]


def replicate():
    import torch

    original = r.checked()
    cfg = spec()
    results = {}
    files = {}

    def save(k, ids, corrected):
        files[k] = persist(k, ids, corrected)

    with s.focus.deployed() as (engine, _):
        panels = base.batches(engine.tok)
        with torch.no_grad():
            raw = base.logits(engine, panels)
            if base.measurements(raw, panels) != read(s.DONE)["data"]["base"]:
                raise ValueError("Changed parent")
        fit, check = [
            [s.n.transfer.encode(engine.tok, x) for x in group]
            for group in s.calibration()
        ]
        grams = [torch.zeros(b.WIDTH, b.WIDTH, device="cuda") for _ in range(r.N)]
        first = r.orders(*s.measure(engine, fit, block=1, grams=grams))
        held = s.measure(engine, check, block=1)[0]
        repeat = r.orders(*s.measure(engine, fit, block=1))
        with torch.no_grad():
            base.check_equal(raw, base.logits(engine, panels))
            for k in r.ARMS:
                a, z = r.arrange(first, k), r.arrange(repeat, k)
                differences = compare(a, z, s.WIDTH)
                initial = digest(a.cpu().tolist()) == original[k]["order"]
                print("Repeat", k, initial, differences, flush=True)
                trial = r.test_arm(
                    engine, panels, raw, grams, first, k, held, persist=save
                )
                if not trial["simple"]["match"]["exact"] or trial["order"] != digest(
                    a.cpu().tolist()
                ):
                    raise ValueError("Replay does not match")
                results[k] = {
                    "sha256": files[k],
                    "trial": trial,
                    "initial": initial,
                    "variation": differences,
                }
    write(DONE, {"config": cfg, "results": results, "digest": digest(results)})


def checked():
    data = read(DONE)
    results = data["results"]
    if (
        data["config"] != spec()
        or set(results) != set(r.ARMS)
        or digest(results) != data["digest"]
        or any(not v["trial"]["simple"]["match"]["exact"] for v in results.values())
    ):
        raise ValueError("Changed replication")
    return results


def job():
    from campaign import Work

    return Work(
        "channel-order-replication",
        DONE,
        ("./torch-run", "channel_replay.py"),
        (r.DONE,),
    )


def report():
    from followups import row

    if not DONE.exists():
        return []
    original = r.checked()
    rows = []
    for key, entry in checked().items():
        v = entry["variation"]
        numbers = []
        for group in (original[key], entry["trial"]):
            for scores in (group["simple"]["physical"], group["corrected"]["scores"]):
                numbers.append(sum(x["exact"] for x in scores.values()))
        rows.append(
            row(
                r.ARMS[key],
                "Yes" if entry["initial"] else "No",
                v["changed"],
                v["distance"],
                v["lost"],
                *numbers,
            )
        )
    return [
        "### Can we repeat the channel order?",
        "",
        "The first export stopped because the sensitivity ranking changed when recomputed. Only its digest had been retained. We repeated the full intervention and saved the exact channel indices and fitted matrices locally. Same checks the complete new ordering against the original digest. The next three columns compare two new measurements on identical inputs. Changed counts positions with a different channel. Shift is the largest movement within a layer. Replaced counts channels that crossed the retention boundary out of 93,184 kept. These repeats check numerical stability on the same examples.",
        "",
        "The final four columns count correct rule tokens out of 72. Export uses the saved repeat and verifies its results again before encoding.",
        "",
        "| Order | Same | Changed | Shift | Replaced | First cut | First refit | Repeat cut | Repeat refit |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    if not DONE.exists():
        replicate()
    checked()
