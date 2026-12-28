"""Exchange quantized blocks using complete teacher actions and paired month loss."""

import argparse
import gc

import argument_data as a
import block_trade as z
import month_stages
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t = z.t
GUIDES = {
    "14B": ("dense", "request", "requestcontrol"),
    "8B": ("middle", "erequest", "erequestcontrol"),
}


def keys(n, teacher):
    return [f"track-{n}-{tag}" for tag in GUIDES[teacher][1:]]


def teacher_for(tag):
    return next(k for k, v in GUIDES.items() if tag in v[1:])


def marker(n, teacher):
    if teacher not in GUIDES:
        raise ValueError("Wrong guide")
    return t.marker(n).with_name(f"argument-{n}-{teacher}.json")


def config(n, teacher):
    parent = t.checked(z.w.pg.base(n))
    return {
        **t.spec(n),
        "requests": 1,
        "teacher": list(z.w.MODELS[GUIDES[teacher][0]]),
        "tasks": digest(a.panels()),
        "encoded": a.TOKENS,
        "arms": keys(n, teacher),
        "start": digest(parent["drop"]),
        "local": parent["sha256"],
        "random_seed": z.SEED,
        "rounds": z.STEPS,
        "batch": z.BATCH,
        "sizes": list(z.SIZES),
    }


def reasons(full, fold):
    out = []
    for inp, loc in z.batches(full, fold):
        if min(loc) < 64:
            if max(loc) >= 64:
                raise ValueError("Mixed contexts")
            out.append((inp, loc))
    if sorted(i for _, loc in out for i in loc) != list(range(64)):
        raise ValueError("Incorrect anchor split")
    return out


def measure(engine, task, mask=None):
    import torch

    train = mask is not None and mask.requires_grad
    reason, actions = task
    result = {"reason": [None] * 64, "actions": []}
    with torch.set_grad_enabled(train), z.apply(engine, mask):
        for inp, loc, truth in reason:
            logits = z.w.logits(engine, inp)
            kl = torch.nn.functional.kl_div(
                logits.log_softmax(-1), truth, reduction="none"
            ).sum(-1)
            if train:
                (kl.sum() / 256).backward()
            for i, v in zip(loc, kl.detach().tolist(), strict=True):
                result["reason"][i] = v
            del kl, logits
        for inp, labels, layout in actions:
            loss, rows = a.costs(z.w.logits(engine, inp), labels, layout)
            if train:
                loss.backward()
            result["actions"].extend(rows)
            del loss
    a.parts(result)
    return result


def tasks(engine, full, reference):
    import torch

    batch = t.calibration(engine.tok, "cuda")
    if not torch.equal(full[0], batch[0]) or any(
        not torch.equal(x, y) for x, y in zip(full[1], batch[1], strict=True)
    ):
        raise ValueError("Changed calibration")
    return [
        (
            [
                (inp, loc, truth)
                for (inp, loc), truth in zip(
                    reasons(batch, fold), reference[fold], strict=True
                )
            ],
            list(a.batches(rows, engine.tok.pad_token_id, z.BATCH, "cuda")),
        )
        for fold, rows in enumerate(a.encode(engine.tok))
    ]


def run(n, teacher):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(n, teacher)
    base = z.w.pg.base(n)
    start = t.checked(base)["drop"]

    def sources():
        if (
            checksum(t.path(base)) != cfg["local"]
            or checksum(t.b.o.path(t.b.SOURCE)) != cfg["parent"]
        ):
            raise ValueError("Changed original")

    sources()
    with torch.no_grad():
        big = z.w.Student(role=GUIDES[teacher][0], direct=True)
        full = t.calibration(big.tok, "cuda")
        reference = [
            [z.w.logits(big, inp).softmax(-1) for inp, _ in reasons(full, fold)]
            for fold in (0, 1)
        ]
        del big
        gc.collect()
        torch.cuda.empty_cache()
    with card_focus.deployed(t.b.SOURCE) as (engine, gg):
        panels = tasks(engine, full, reference)
        if any(p.requires_grad for p in engine.model.parameters()):
            raise ValueError("Expected frozen recipient")
        prior = measure(engine, panels[0])

        def loss(plan):
            return a.objective(measure(engine, panels[0], z.mask_tensor(plan, "cuda")))

        def derivative(plan):
            gate = z.mask_tensor(plan, "cuda", True)
            value = a.objective(measure(engine, panels[0], gate))
            if (
                gate.grad is None
                or not torch.isfinite(gate.grad).all()
                or not gate.grad.abs().sum()
            ):
                raise ValueError("Missing gradient")
            return value, gate.grad.tolist()

        print("Search", n, teacher, flush=True)
        plans, history = z.search(start, loss, derivative)
        data = {"history": history, "results": {}}
        with torch.no_grad():
            for k, plan in zip((base, *keys(n, teacher)), (start, *plans), strict=True):
                mask = z.mask_tensor(plan, "cuda")
                masked = measure(engine, panels[0], mask)
                if k == base:
                    sha = cfg["local"]
                    with z.w.decoded(engine, gg, t.path(k), plan, True):
                        scores = [measure(engine, p) for p in panels]
                else:
                    with t.rollback(engine) as orig:
                        for layer, w, drop in zip(
                            t.core.layers_of(engine), orig, plan, strict=True
                        ):
                            t.core.assign(layer, t.gather(w, drop, t.b.BLOCK))
                        scores = [measure(engine, p) for p in panels]
                        sha = t.save_reload(engine, gg, k, plan)
                        if scores != [measure(engine, p) for p in panels]:
                            raise ValueError("Changed reload")
                if measure(engine, panels[0]) != prior:
                    raise ValueError("Failed rollback")
                data["results"][k] = {
                    "drop": plan,
                    "sha256": sha,
                    "masked": masked,
                    "physical": scores,
                }
                print(k, "physical", *[a.objective(v) for v in scores], flush=True)
    sources()
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(n, teacher, doc, config(n, teacher))
    write(marker(n, teacher), doc)
    checked(keys(n, teacher)[0])


def verify(n, teacher, doc, cfg):
    data = doc["data"]
    base = z.w.pg.base(n)
    results = data["results"]
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or set(results) != {base, *keys(n, teacher)}
        or cfg["local"] != results[base]["sha256"]
        or digest(results[base]["drop"]) != cfg["start"]
    ):
        raise ValueError("Different search")
    plans, values = z.replay(results[base]["drop"], data["history"])
    if data["history"][0][0]["values"][0] != a.objective(results[base]["masked"]):
        raise ValueError("Different initial score")
    for k, plan, v in zip(keys(n, teacher), plans, values, strict=True):
        r = results[k]
        if r["drop"] != plan or a.objective(r["masked"]) != v:
            raise ValueError("Changed endpoint")
        manifest = {
            **t.spec(n),
            "format": k,
            "sha256": r["sha256"],
            "plan": digest([{k: {"drop": x}} for x in plan]),
        }
        if (
            t.path(k).stat().st_size != cfg["bytes"]
            or read(t.path(k).with_suffix(".json")) != manifest
            or (plan == results[base]["drop"]) != (r["sha256"] == cfg["local"])
        ):
            raise ValueError("Different packed model")
    for rec in results.values():
        if len(rec["physical"]) != 2:
            raise ValueError("Missing fold")
        for score in rec["physical"]:
            a.parts(score)
    return results


def checked(k):
    n, tag = t.role(k)
    teacher = teacher_for(tag)
    cfg = config(n, teacher)
    return {**cfg, **verify(n, teacher, read(marker(n, teacher)), cfg)[k]}


def job(n, teacher):
    from campaign import Work

    return Work(
        f"argument-{n}-{teacher}",
        marker(n, teacher),
        ("./torch-run", "argument_fit.py", str(n), teacher),
        (t.marker(n), month_stages.marker),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("n", type=int, choices=t.WIDTHS)
    cli.add_argument("teacher", choices=GUIDES)
    args = cli.parse_args()
    run(args.n, args.teacher)
