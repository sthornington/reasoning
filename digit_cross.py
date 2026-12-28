"""Separate the information entering a block from the weights acting on it."""

import argparse
from contextlib import contextmanager

import digit_edit as e
import trained_order
from inquiry import write
from skills_probe import digest
from width_study import read

f, r, b, s = e.f, e.r, e.b, e.s
DONE = f.ROOT / "cross.json"
REPEAT = f.ROOT / "cross-repeat.json"
SITES = (20, 21, 22)
ALIGN_SEEDS = (794036, 794037)
REPEAT_SEEDS = (828913, 828914)
REPEAT_PIN = "0cd58004a8940761a63033c1ca201e52661cc8dce047c69bdb14ebdc63b859ae"
SEEDS = (640831, 640832)
PINNED = "b0b3c383b8bc624e518135eb7380a3a79714e0faa8b44fd36ca8ef9f94c52922"
CELLS = ("NN", "NW", "WN", "WW")
STAGES = ("input", "gate", "up", "product")


def prompts(repeat=False):
    if repeat:
        rows = f.cases(f.SEEDS[:2] + REPEAT_SEEDS)
        alignment = f.cases(f.SEEDS[:2] + ALIGN_SEEDS)
        f.d.check_overlap(
            f.d.panel()
            + f.cases()
            + prompts()[f.SPLIT :]
            + alignment[f.SPLIT :]
            + rows[f.SPLIT :]
        )
        return rows
    rows = f.cases(f.SEEDS[:2] + SEEDS)
    f.d.check_overlap(f.d.panel() + f.cases() + rows[f.SPLIT :])
    return rows


@trained_order.source_snapshot()
def config(repeat=False):
    result = e.checked()
    return {
        "version": 1,
        "sites": list(SITES),
        "fit": digest(result),
        "tokens": REPEAT_PIN if repeat else PINNED,
        "data": digest(prompts(repeat)),
        "reference": f.config()["model"],
    }


def score_predictions(full, digit, rows):
    target = [y for _, _, y in rows]
    return {
        "full": f.accuracy(full, target),
        "digits": f.accuracy(digit, target),
        "nondigits": sum(x != y for x, y in zip(full, digit, strict=True)),
    }


def decisions(engine, rows, *, capture=False):
    import torch

    digit_ids = torch.tensor(
        [engine.tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)],
        device="cuda",
    )
    inputs = {i: [] for i in SITES}
    outputs = {i: [] for i in SITES}
    handles = []

    def hook(i):
        def grab(module, args, out):
            inputs[i].append(args[0][idx, end].clone())
            outputs[i].append(out[idx, end].clone())

        return grab

    full = []
    digit = []
    try:
        if capture:
            layers = s.n.base.core.layers_of(engine)
            for i in SITES:
                handles.append(layers[i].mlp.register_forward_hook(hook(i)))
        for start in range(0, len(rows), 16):
            group = rows[start : start + 16]
            batch = s.n.transfer.batch(
                [(x, [2]) for x, _, _ in group], engine.tok.pad_token_id, "cuda"
            )
            idx, end, _ = batch[1]
            logits, _ = s.n.forward(engine, batch)
            full.extend(logits.argmax(1).tolist())
            digit.extend(digit_ids[logits[:, digit_ids].argmax(1)].tolist())
    finally:
        for h in handles:
            h.remove()
    if not capture:
        return score_predictions(full, digit, rows)
    return (
        score_predictions(full[f.SPLIT :], digit[f.SPLIT :], rows[f.SPLIT :]),
        {i: torch.cat(inputs[i]) for i in SITES},
        {i: torch.cat(outputs[i]) for i in SITES},
    )


def components(x, matrices, act):
    import torch.nn.functional as F

    gate, up, _ = matrices
    g = act(F.linear(x, gate))
    u = F.linear(x, up)
    return {"input": x, "gate": g, "up": u, "product": g * u}


def response(parts, matrices, adapter):
    import torch.nn.functional as F

    h = parts["product"]
    return F.linear(h, matrices[2]) + s.d.adapter(h, *adapter)


@contextmanager
def replace_output(module, outputs, ends):
    """Modify only the last position and leave the residual path untouched."""
    import torch

    cursor = 0
    if len(outputs) != len(ends):
        raise ValueError("Missing block outputs")

    def hook(module, args, out):
        nonlocal cursor
        n = len(out)
        stop = cursor + n
        if stop > len(ends):
            raise ValueError("Extra group")
        result = out.clone()
        result[torch.arange(n, device=out.device), ends[cursor:stop]] = outputs[
            cursor:stop
        ].to(out)
        cursor = stop
        return result

    handle = module.register_forward_hook(hook)
    try:
        yield
        if cursor != len(ends):
            raise ValueError("Incomplete substitution")
    finally:
        handle.remove()


def retain(engine):
    weights = s.n.base.core.remember(engine)
    return {i: tuple(t.detach() for t in weights[i]) for i in SITES}


def cell(layer, source, weights, adapter, raw, labels):

    parts = components(source, weights, layer.mlp.act_fn)
    features = {k: f.probe(x, labels)["answer"] for k, x in parts.items()}
    outputs = response(parts, weights, adapter)
    err = None
    if raw is not None:
        err = float((outputs.float() - raw.float()).norm() / raw.float().norm())
        if not 0 <= err < 0.01:
            raise ValueError(f"Block reconstruction error {err}")
        outputs = raw
    return features, outputs[f.SPLIT :], err


def run(repeat=False):
    import torch

    cfg = config(repeat)
    parent = cfg["reference"]
    questions = prompts(repeat)
    labels = f.labels(questions)
    scores = {}
    inputs, outputs, adapters, matrices = {}, {}, {}, {}
    with torch.no_grad(), s.card_focus.deployed(s.n.SOURCE) as (engine, g):
        rows = f.material(engine.tok, questions)
        if digest(rows) != cfg["tokens"]:
            raise ValueError("Changed pairs")
        matrices["W"] = retain(engine)
        adapters["W"] = b.donor(g)
        with s.d.install(engine, adapters["W"]):
            scores["wide"], inputs["W"], outputs["W"] = decisions(
                engine, rows, capture=True
            )
    del engine
    torch.cuda.empty_cache()
    test = rows[f.SPLIT :]
    ends = torch.tensor([pos[-1] for _, pos, _ in test], device="cuda")
    sites = {}
    with torch.no_grad(), b.narrow(parent["origin"]) as (engine, g):
        if f.material(engine.tok, questions) != rows:
            raise ValueError("Different recipient questions")
        layers = s.n.base.core.layers_of(engine)
        matrices["N"] = retain(engine)
        adapters["N"] = b.load_adapter(
            g, r.n.path(r.PARENT), parent["parent"], b.fold.WIDTH
        )
        ref = read(e.DONE)["data"]["edits"]
        for arm in e.FILES:
            fitted = b.load_adapter(g, e.path(arm), ref[arm]["sha256"], b.fold.WIDTH)
            with s.d.install(engine, fitted):
                scores[arm] = decisions(engine, test)
            print(arm, scores[arm]["full"], flush=True)
        with s.d.install(engine, adapters["N"]):
            scores["small"], inputs["N"], outputs["N"] = decisions(
                engine, rows, capture=True
            )
            for i in SITES:
                rec = {}
                for key in CELLS:
                    src, w = key
                    raw = outputs[src][i] if w == src else None
                    features, y, err = cell(
                        layers[i],
                        inputs[src][i],
                        matrices[w][i],
                        adapters[w][i],
                        raw,
                        labels,
                    )
                    with replace_output(layers[i].mlp, y, ends):
                        out = decisions(engine, test)
                    rec[key] = {"probes": features, "error": err, "model": out}
                if rec["NN"]["model"] != scores["small"]:
                    raise ValueError("Invalid same-model replay")
                sites[str(i)] = rec
                print(
                    "Crossed", i, [rec[k]["model"]["full"] for k in CELLS], flush=True
                )
        for i in SITES:
            # A weight-only intervention, with the model receiving its own states.
            new = list(adapters["N"])
            new[i] = adapters["W"][i]
            try:
                s.n.base.core.assign(layers[i], matrices["W"][i])
                with s.d.install(engine, new):
                    scores[str(i)] = decisions(engine, test)
            finally:
                s.n.base.core.assign(layers[i], matrices["N"][i])
        with s.d.install(engine, adapters["N"]):
            if decisions(engine, test) != scores["small"]:
                raise ValueError("Weight rollback failed")
    if config(repeat) != cfg:
        raise ValueError("Changed source")
    data = {"scores": scores, "sites": sites}
    validate(data)
    write(
        REPEAT if repeat else DONE,
        {"config": cfg, "digest": digest(data), "data": data},
    )


def validate(data):
    scores = data["scores"]
    if set(scores) != {"wide", "small", *e.FILES, *map(str, SITES)} or set(
        data["sites"]
    ) != set(map(str, SITES)):
        raise ValueError("Missing trial")
    models = list(scores.values())
    checks = []
    for rec in data["sites"].values():
        if set(rec) != set(CELLS) or rec["NN"]["model"] != scores["small"]:
            raise ValueError("Incomplete comparison")
        for key, part in rec.items():
            err = part["error"]
            if (err is None) != (key in ("WN", "NW")) or (
                err is not None and not 0 <= err < 0.01
            ):
                raise ValueError("Invalid reconstruction")
            models.append(part["model"])
            checks.extend(part["probes"][k] for k in STAGES)
    for run in models:
        a, b = run["full"], run["digits"]
        if (
            not 0 <= run["nondigits"] <= 400
            or not all(u <= x and v <= y for (u, v), (x, y) in zip(a, b, strict=True))
            or sum(x - u for (u, _), (x, _) in zip(a, b, strict=True))
            > run["nondigits"]
        ):
            raise ValueError("Invalid digit-only comparison")
        checks.extend([a, b])
    for block in checks:
        if len(block) != 4 or any(
            not (0 <= n <= 100 and max(0, n - 50) <= p <= n // 2) for n, p in block
        ):
            raise ValueError("Invalid accuracy")


def checked(repeat=False):
    doc = read(REPEAT if repeat else DONE)
    data = doc["data"]
    if doc["config"] != config(repeat) or doc["digest"] != digest(data):
        raise ValueError("Changed factorial")
    validate(data)
    return data


def job(repeat=False):
    from campaign import Work

    if repeat:
        return Work(
            "cross-digit-block-repeat",
            REPEAT,
            ("./torch-run", "digit_cross.py", "--repeat"),
            (DONE,),
        )
    return Work("cross-digit-block", DONE, ("./torch-run", "digit_cross.py"), (e.DONE,))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", action="store_true")
    run(parser.parse_args().repeat)
