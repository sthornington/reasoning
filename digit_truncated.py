"""Test component probes again on unseen lengths, ending each input at the measured token."""

from contextlib import ExitStack

import digit_parts as p
import digit_sort as v
from inquiry import write
from skills_probe import digest
from width_study import read

f, s, b, r = p.f, v.s, v.b, v.a.r
DONE = f.ROOT / "parts-truncated.json"
MODELS = {"small": "1.71B", "wide": "2.69B"}


def config():
    qs = v.panel()
    return {
        "version": 1,
        "replay": digest(p.checked()),
        "protocol": p.config(),
        "source": f.config()["model"],
        "panel": digest(qs),
        "labels": digest(p.labels(qs)),
        "tokens": v.PIN,
    }


def truncate(rows, j):
    if j not in range(3):
        raise ValueError("Invalid cutoff")
    out = []
    for ids, pos, _ in rows:
        if not 0 <= pos[0] < pos[1] < pos[2] == len(ids) - 1:
            raise ValueError("Invalid position")
        out.append((ids[: pos[j] + 1], [2]))
    return out


def states(engine, rows, j):
    import torch

    core = s.n.base.core
    layers = core.layers_of(engine)
    values = {i: [] for i in f.SITES}

    def capture(i):
        def save(module, args):
            values[i].append(args[0][idx, end].clone())

        return save

    with ExitStack() as hooks:
        for i in f.SITES:
            handle = layers[i].mlp.down_proj.register_forward_pre_hook(capture(i))
            hooks.callback(handle.remove)
        for k in range(0, len(rows), 16):
            examples = truncate(rows[k : k + 16], j)
            tokens, (idx, end, _) = s.n.transfer.batch(
                examples, engine.tok.pad_token_id, "cuda"
            )
            core.backbone_of(engine)(input_ids=tokens, use_cache=False)
    return {i: torch.cat(x) for i, x in values.items()}


def collect(engine, qs):
    import torch

    rows = f.material(engine.tok, qs)
    if digest(rows) != v.PIN:
        raise ValueError("Different tokens")
    train = torch.tensor(p.labels(qs[:400]), device="cuda")
    data = {str(i): {} for i in f.SITES}
    for j, pos in enumerate(f.POSITIONS):
        x = states(engine, rows, j)
        predictions = {
            i: p.predict(z[:400], train, z[400:]).cpu() for i, z in x.items()
        }
        gold = torch.tensor(p.labels(qs[400:]))
        for i, y in predictions.items():
            data[str(i)][pos] = p.score(y, gold)
        print(pos, data["21"][pos]["both"], flush=True)
        del x
    p.validate(data)
    return data


def checked():
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed replication")
    if set(doc["data"]) != set(MODELS):
        raise ValueError("Missing model")
    for stats in doc["data"].values():
        p.validate(stats)
    return doc["data"]


def run():
    import torch

    cfg = config()
    parent = cfg["source"]
    qs = v.panel()
    data = {}
    with (
        torch.no_grad(),
        s.card_focus.deployed(s.n.SOURCE) as (engine, lib),
        s.d.install(engine, b.donor(lib)),
    ):
        data["wide"] = collect(engine, qs)
    del engine
    torch.cuda.empty_cache()
    with torch.no_grad(), b.narrow(parent["origin"]) as (engine, lib):
        orig = b.load_adapter(lib, r.n.path(r.PARENT), parent["parent"], b.fold.WIDTH)
        with s.d.install(engine, orig):
            data["small"] = collect(engine, qs)
    if config() != cfg:
        raise ValueError("Changed source files")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def report():
    if not DONE.exists():
        return []
    data = checked()
    lines = [
        "## Does the result survive physically shorter inputs?",
        "",
        (
            "We trained on all 400 original examples with three or five intermediate changes. "
            "We tested on 400 fresh questions with four or six changes from the channel sorting experiment. "
            "The templates stay the same. Each forward pass ends at its measurement point. "
            "The columns have the same meaning as above, with every score out of 400. "
            "Probes are fitted separately for each model. The external sum is computed outside the model."
        ),
        "",
    ]
    for k, model in MODELS.items():
        lines += [
            f"### Component predictions for the {model} student",
            "",
            *p.table(data[k]),
        ]
    return lines


def job():
    from campaign import Work

    return Work(
        "digit-parts-truncated", DONE, ("./torch-run", "digit_truncated.py"), (p.DONE,)
    )


if __name__ == "__main__":
    run()
