"""Distill verified teacher rule reversals into a four-site rank-eight GGUF adapter."""

import argparse
import math
import random
from contextlib import ExitStack, contextmanager

import down_lora as dl
import rule_sites as s
import transfer
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r = s.r
SEED = 831949
EPOCHS = 6
RATE = 0.0005
BATCH = 4
LAMBDA = 0.25


def path(k):
    if k not in r.ALL:
        raise ValueError("Unregistered teaching condition")
    return r.ROOT / "fit" / (k + ".gguf")


def marker(k):
    if k in r.rm.REPAIR:
        return r.ROOT / "rule-repair.json"
    if k in r.rm.SUBSET:
        return r.ROOT / "rule-subset.json"
    if k in r.NULL:
        return r.ROOT / "rule-null.json"
    if k in r.REUSE:
        return r.ROOT / "rule-reuse.json"
    if k in r.BLEND:
        return r.ROOT / "rule-blend.json"
    if k in r.MATCH:
        return r.ROOT / "rule-match.json"
    if k in r.PROTECT:
        return r.ROOT / "rule-protect.json"
    if k in r.REDUCED:
        return r.ROOT / "rank-four.json"
    return path(k).with_suffix(".json")


def paired(qs, rows, verified):
    if len(qs) != len(rows) or len(qs) % 2:
        raise ValueError("Missing teacher rows")
    result = []
    for i in range(0, len(qs), 2):
        pair = qs[i : i + 2]
        targets = rows[i : i + 2]
        if pair[0].uid.rsplit("-", 1)[0] != pair[1].uid.rsplit("-", 1)[0] or any(
            not q.uid.startswith("train-") or q.uid != v["uid"]
            for q, v in zip(pair, targets, strict=True)
        ):
            raise ValueError("Crossed teaching pair")
        if not all(verified[q.uid] for q in pair):
            continue
        values = [
            (q.uid, q.prompt, v["pred"].strip())
            for q, v in zip(pair, targets, strict=True)
        ]
        if (
            any(
                q.answer.casefold() != gold.casefold()
                for q, (_, _, gold) in zip(pair, values, strict=True)
            )
            or values[0][-1].casefold() == values[1][-1].casefold()
        ):
            raise ValueError("Invalid teaching label")
        result.append(values)
    if not result:
        raise ValueError("No verified training pairs")
    return result


def schedule(n):
    steps = []
    rng = random.Random(SEED)
    for _ in range(EPOCHS):
        indices = list(range(n))
        rng.shuffle(indices)
        steps.extend(indices[j : j + BATCH] for j in range(0, n, BATCH))
    return steps


def configuration(k):
    if k not in r.TRAINED:
        raise ValueError("Training requires an original adapter")
    path(k)
    survey = s.checked()
    best, control = s.select(survey["discovery"])
    data, ok = r.checked("teacher", "train")
    pairs = paired(r.panels()["train"], data["rows"], ok)
    coverage = {
        kind: sum(x[0][0].split("-")[1] == kind for x in pairs) for kind in r.DOMAINS
    }
    steps = schedule(len(pairs))
    extra = {}
    if k in r.PROCESS:
        import rule_work

        if coverage != {"logic": 36, "riddle": 36}:
            raise ValueError("Unexpected process training coverage")
        extra["curriculum"] = digest(rule_work.lessons(pairs))
        extra["process_tokens"] = rule_work.TOKENS[k]
        extra["work_weight"] = 0.5
    if k in r.BALANCE:
        import rule_balance

        extra["curriculum"] = digest(
            rule_balance.curriculum(pairs, k == "rule-balanced")
        )
    return {
        **extra,
        "version": 1,
        "key": k,
        "source": s.config(),
        "interventions": digest(survey),
        "teacher": data["checksum"],
        "pairs": digest(pairs),
        "coverage": coverage,
        "steps": len(steps),
        "order": digest(steps),
        "seed": SEED,
        "layers": control if k in ("rule-quiet", "rule-work-quiet") else best,
        "reverse": k == "rule-reversed",
        "rank": dl.RANK,
        "alpha": dl.ALPHA,
        "rate": RATE,
        "batch": BATCH,
        "epochs": EPOCHS,
        "contrast": LAMBDA,
    }, pairs


def distinguishing(a, b):
    for i, (u, v) in enumerate(zip(a, b, strict=False)):
        if u != v:
            if 2 in (u, v):
                break
            return i
    raise ValueError("Answers share an entire token prefix")


def encode(tok, pairs, reverse, *, expected=None):
    if expected is None:
        expected = r.cached("train", "direct")
    encoded = []
    for pair in pairs:
        result = []
        for j, (_, question, _) in enumerate(pair):
            target = pair[j ^ int(reverse)][-1]
            prompt, answer = transfer.encode(
                tok, {"system": r.live.DIRECT, "user": question, "gold": target}
            )
            if prompt != expected[r.live.DIRECT, question] or answer[-1] != 2:
                raise ValueError("Changed direct format")
            result.append((prompt, answer))
        distinguishing(result[0][1], result[1][1])
        encoded.append(result)
    return encoded


def objective(logits, labels, targets):
    import torch
    import torch.nn.functional as F

    offsets = []
    alt = []
    sizes = []
    start = 0
    for i, a in enumerate(targets):
        b = targets[i ^ 1]
        j = distinguishing(a, b)
        offsets.append(start + j)
        alt.append(b[j])
        sizes.append(len(a))
        start += len(a)
    if start != len(labels):
        raise ValueError("Wrong loss alignment")
    ce = F.cross_entropy(logits, labels, reduction="none")
    full = torch.stack([x.mean() for x in ce.split(sizes)]).mean()
    idx = labels.new_tensor(offsets)
    delta = logits[idx, labels[idx]] - logits[idx, labels.new_tensor(alt)]
    contrast = F.softplus(-delta).mean()
    return full + LAMBDA * contrast


@contextmanager
def install(body, sites, params):
    with ExitStack() as stack:
        for i, pair in zip(sites, params, strict=True):
            handle = body.layers[i].mlp.down_proj.register_forward_hook(
                s.c.condition(pair)
            )
            stack.callback(handle.remove)
        yield


def predict(engine, examples):
    inputs, (rows, positions, labels) = transfer.batch(
        examples, engine.tok.pad_token_id, "cuda"
    )
    body = s.t.core.backbone_of(engine)
    hidden = body(input_ids=inputs, use_cache=False).last_hidden_state
    return engine.model.lm_head(hidden[rows, positions]).float(), labels


def train(engine, body, cfg, records, *, epochs=None, dimensions=(6144, dl.HIDDEN)):
    import torch

    torch.manual_seed(SEED)
    if not cfg["layers"] or any(
        (proj.in_features, proj.out_features) != dimensions
        for proj in (body.layers[i].mlp.down_proj for i in cfg["layers"])
    ):
        raise ValueError("Wrong physical recipient")
    width, hidden = dimensions
    params = dl.init([range(width) for _ in cfg["layers"]], "cuda", hidden=hidden)
    flat = [a for pair in params for a in pair]
    opt = torch.optim.AdamW(
        flat, lr=RATE, betas=(0.9, 0.98), weight_decay=0, fused=True
    )
    losses = []
    steps = schedule(len(records))
    visits = [0] * len(records)
    loss_fn = objective
    if cfg["key"] in r.PROCESS:
        import rule_work

        if epochs is None:
            raise ValueError("Missing process curriculum")
        loss_fn = rule_work.objective
        if cfg["key"] == rule_work.PILOT:
            from functools import partial

            loss_fn = partial(rule_work.objective, boundary=rule_work.PILOT_BOUNDARY)
    with torch.enable_grad(), install(body, cfg["layers"], params):
        for i, block in enumerate(steps, 1):
            examples = []
            for j in block:
                examples.extend(records[j] if epochs is None else epochs[visits[j]][j])
                visits[j] += 1
            opt.param_groups[0]["lr"] = (
                RATE
                * min(1, i / 5)
                * (0.55 + 0.45 * math.cos(math.pi * i / len(steps)))
            )
            opt.zero_grad(set_to_none=True)
            values, labels = predict(engine, examples)
            loss = loss_fn(values, labels, [q[1] for q in examples])
            loss.backward()
            if any(a.grad is None for a in flat):
                raise ValueError("Disconnected update")
            torch.nn.utils.clip_grad_norm_(flat, 1, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
            if i % 8 == 0 or i == len(steps):
                print(cfg["key"], i, len(steps), round(losses[-1], 4), flush=True)
    if set(visits) != {EPOCHS}:
        raise ValueError("Unequal exposure")
    return [(a.detach().half(), b.detach().half()) for a, b in params], losses


def checked(k):
    if k in r.rm.REPAIR:
        import rule_repair

        return rule_repair.checked()["files"][k]
    if k in r.rm.SUBSET:
        import rule_subset

        return rule_subset.checked()["files"][k]
    if k in r.NULL:
        import rule_null

        return rule_null.checked()["files"][k]
    if k in r.REUSE:
        import rule_reuse

        return rule_reuse.checked()["files"][k]
    if k in r.BLEND:
        import rule_blend

        return rule_blend.checked()["files"][k]
    if k in r.MATCH:
        import rule_match

        return rule_match.checked()["files"][k]
    if k in r.PROTECT:
        import rule_protect

        return rule_protect.checked()["files"][k]
    if k in r.REDUCED:
        import rule_split

        return rule_split.checked()["files"][k]
    cfg, _ = configuration(k)
    obj = read(marker(k))
    info = obj["data"]
    if (
        obj["config"] != cfg
        or digest(info) != obj["digest"]
        or info["sha256"] != checksum(path(k))
        or info["bytes"] != path(k).stat().st_size
        or info["adapter_parameters"]
        != len(cfg["layers"]) * (6144 + dl.HIDDEN) * dl.RANK
        or info["bytes"] < 2 * info["adapter_parameters"]
        or len(info["losses"]) != cfg["steps"]
        or any(not 0 <= v < math.inf for v in info["losses"])
        or not 0 < info["change"] < math.inf
    ):
        raise ValueError("Unverified teaching run")
    return {**cfg, **info}


def run(k):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, pairs = configuration(k)
    s.check_files(cfg["source"])
    path(k).parent.mkdir(exist_ok=True, parents=True)
    with (
        torch.no_grad(),
        card_focus.deployed(s.t.b.SOURCE) as (engine, gg),
        s.recipient(engine, gg) as body,
    ):
        epochs = None
        if k in r.PROCESS:
            import rule_work

            lessons = rule_work.lessons(pairs)
            if digest(lessons) != cfg["curriculum"]:
                raise ValueError("Changed calculation schedule")
            epochs = rule_work.encoded(engine.tok, lessons, k)
            if digest(epochs) != cfg["process_tokens"]:
                raise ValueError("Changed training token stream")
            samples = epochs[0]
        else:
            samples = encode(engine.tok, pairs, cfg["reverse"])
        if k in r.BALANCE:
            import rule_balance

            rotated = rule_balance.curriculum(pairs, k == "rule-balanced")
            if digest(rotated) != cfg["curriculum"]:
                raise ValueError("Changed role schedule")
            epochs = rule_balance.encode(engine.tok, rotated)
        check = [q for j in samples[:4] for q in j]
        base = predict(engine, check)[0]
        params, losses = train(engine, body, cfg, samples, epochs=epochs)
        with install(body, cfg["layers"], params):
            expected = predict(engine, check)[0]
        fresh = dl.export(gg, path(k), params, layers=cfg["layers"])
        with install(body, cfg["layers"], fresh):
            new = predict(engine, check)[0]
        if (
            not torch.equal(expected, new)
            or torch.equal(base, new)
            or not torch.equal(base, predict(engine, check)[0])
        ):
            raise ValueError("Failed adapter export or rollback")
        data = {
            "sha256": checksum(path(k)),
            "bytes": path(k).stat().st_size,
            "adapter_parameters": sum(v.numel() for p in fresh for v in p),
            "losses": losses,
            "change": float((base - new).abs().max()),
        }
    s.check_files(cfg["source"])
    if cfg != configuration(k)[0]:
        raise ValueError("Changed training inputs")
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    checked(k)


def job(k):
    from campaign import Work

    return Work(
        "rule-fit-" + k,
        marker(k),
        ("./torch-run", "rule_fit.py", k),
        (s.DONE, r.marker("teacher", "train")),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model", choices=r.TRAINED)
    run(cli.parse_args().model)
