"""Fold a training-only correction of the incoming state into the layer 21 weights."""

import argparse
import random

import digit_cross as c
from inquiry import write
from skills_probe import digest
from width_study import read

f, s, b, r = c.f, c.s, c.b, c.r
I = 21
SEEDS = c.ALIGN_SEEDS
PINNED = "ee1c7066fe730de91870111d4cf069e6db42d18db59202efca2b3e4ba52f5858"
DONE = f.ROOT / "align.json"
REPEAT = f.ROOT / "align-repeat.json"
ARMS = ("unaltered", "matched", "shuffled")


def panel(repeat=False):
    if repeat:
        return c.prompts(True)
    rows = f.cases(f.SEEDS[:2] + SEEDS)
    f.d.check_overlap(
        f.d.panel() + f.cases() + c.prompts()[f.SPLIT :] + rows[f.SPLIT :]
    )
    return rows


def config(repeat=False):
    result = c.checked()
    return {
        "version": 1,
        "layer": I,
        "cases": digest(panel(repeat)),
        "tokens": c.REPEAT_PIN if repeat else PINNED,
        "ridge": f.ALPHA,
        "cross": digest(result),
        "reference": f.config()["model"],
    }


def shuffled():
    rng = random.Random(SEEDS[0])
    out = []
    for start in range(0, f.SPLIT, 100):
        indices = list(range(start, start + 100))
        while True:
            rng.shuffle(indices)
            if all(j // 2 != i // 2 for i, j in enumerate(indices, start)):
                break
        out.extend(indices)
    return out


def correction(x, target, anchors):
    """Fit X @ D to the state difference. Earlier positions request no change."""
    import torch

    if x.shape != target.shape or len(anchors) != 2 * len(x):
        raise ValueError("Incomplete calibration")
    rows = torch.cat((x.float(), anchors.float()))
    delta = torch.cat([target.float() - x.float(), torch.zeros_like(anchors).float()])
    gram = rows @ rows.T
    ridge = f.ALPHA * gram.diagonal().mean()
    if not torch.isfinite(ridge) or ridge <= 0:
        raise ValueError("Invalid scale")
    gram.diagonal().add_(ridge)
    return rows.T @ torch.linalg.solve(gram, delta)


def fold(weights, delta):
    result = []
    for w in weights[:2]:
        corrected = (w.float() + w.float() @ delta.T).to(w)
        if not corrected.isfinite().all():
            raise ValueError("Nonfinite correction")
        result.append(corrected)
    return *result, weights[2]


def states(engine, rows):
    import torch

    values = []
    layer = s.n.base.core.layers_of(engine)[I]

    def capture(module, args):
        values.append(args[0][idx[:, None], pos].clone())

    handle = layer.mlp.register_forward_pre_hook(capture)
    try:
        for j in range(0, len(rows), 16):
            group = rows[j : j + 16]
            batch = s.n.transfer.batch(
                [(x, [2]) for x, _, _ in group], engine.tok.pad_token_id, "cuda"
            )
            idx = batch[1][0]
            pos = torch.tensor([p for _, p, _ in group], device="cuda")
            s.n.base.core.backbone_of(engine)(input_ids=batch[0], use_cache=False)
    finally:
        handle.remove()
    out = torch.cat(values)
    return out[: f.SPLIT, 2], out[: f.SPLIT, :2].flatten(0, 1), out[f.SPLIT :, 2]


def run(repeat=False):
    import torch

    cfg = config(repeat)
    parent = cfg["reference"]
    questions = panel(repeat)
    with torch.no_grad(), s.card_focus.deployed(s.n.SOURCE) as (engine, g):
        rows = f.material(engine.tok, questions)
        if digest(rows) != cfg["tokens"]:
            raise ValueError("Different tokenization")
        wide = c.retain(engine)[I]
        adapters = b.donor(g)
        with s.d.install(engine, adapters):
            y, _, ref = states(engine, rows)
        donor = adapters[I]
    del engine, adapters
    torch.cuda.empty_cache()
    test = rows[f.SPLIT :]
    with torch.no_grad(), b.narrow(parent["origin"]) as (engine, g):
        if f.material(engine.tok, questions) != rows:
            raise ValueError("Different recipient")
        old = b.load_adapter(g, r.n.path(r.PARENT), parent["parent"], b.fold.WIDTH)
        with s.d.install(engine, old):
            x, anchors, held = states(engine, rows)
            initial = c.decisions(engine, test)
        # Only the calibration states participate in either fit.
        delta = {
            "matched": correction(x, y, anchors),
            "shuffled": correction(x, y[shuffled()], anchors),
        }
        baseline = (held.float() - ref.float()).norm()

        def error(update):
            return float(
                (held.float() + held.float() @ update - ref.float()).norm() / baseline
            )

        data = {"error": {k: error(v) for k, v in delta.items()}}
        layer = s.n.base.core.layers_of(engine)[I]
        narrow = c.retain(engine)[I]
        for name, weights in (("small", narrow), ("wide", wide)):
            data[name] = {}
            active = list(old)
            if name == "wide":
                active[I] = donor
            try:
                for mode in ARMS:
                    if name == "small" and mode == "unaltered":
                        result = initial
                    else:
                        chosen = (
                            weights
                            if mode == "unaltered"
                            else fold(weights, delta[mode])
                        )
                        s.n.base.core.assign(layer, chosen)
                        with s.d.install(engine, active):
                            result = c.decisions(engine, test)
                    data[name][mode] = result
                    print(name, mode, result["full"], flush=True)
            finally:
                s.n.base.core.assign(layer, narrow)
        with s.d.install(engine, old):
            if c.decisions(engine, test) != initial:
                raise ValueError("Failed rollback")
    validate(data)
    if config(repeat) != cfg:
        raise ValueError("Changed source")
    write(
        REPEAT if repeat else DONE,
        {"config": cfg, "digest": digest(data), "data": data},
    )


def validate(data):
    if set(data["error"]) != set(ARMS[1:]) or not all(
        0 <= v < 1e6 for v in data["error"].values()
    ):
        raise ValueError("Invalid distance")
    for key in ("small", "wide"):
        if set(data[key]) != set(ARMS):
            raise ValueError("Incomplete controls")
        for rec in data[key].values():
            validate_score(rec)


def validate_score(rec):
    if not 0 <= rec["nondigits"] <= f.SPLIT:
        raise ValueError("Invalid response")
    for kind in ("full", "digits"):
        if len(rec[kind]) != 4 or not all(
            0 <= u <= 100 and max(0, u - 50) <= v <= u // 2 for u, v in rec[kind]
        ):
            raise ValueError("Invalid score")
    if sum(
        d - n for (n, _), (d, _) in zip(rec["full"], rec["digits"], strict=True)
    ) > rec["nondigits"] or any(
        d < n or b < p
        for (n, p), (d, b) in zip(rec["full"], rec["digits"], strict=True)
    ):
        raise ValueError("Digit restriction lost valid predictions")


def checked(repeat=False):
    doc = read(REPEAT if repeat else DONE)
    if doc["config"] != config(repeat) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed alignment run")
    validate(doc["data"])
    return doc["data"]


def job(repeat=False):
    from campaign import Work

    if repeat:
        return Work(
            "align-digit-input-repeat",
            REPEAT,
            ("./torch-run", "digit_align.py", "--repeat"),
            (DONE,),
        )
    return Work("align-digit-input", DONE, ("./torch-run", "digit_align.py"), (c.DONE,))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", action="store_true")
    run(parser.parse_args().repeat)
