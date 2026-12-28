"""Localize the loss of first web calls at fixed channel identities and Q3 size."""

import math
from contextlib import ExitStack
from statistics import mean

import deletion_cost as d
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, x = d.t, d.x
FIT = d.key(24, "impact")
RAW = d.key(24, "rawindividual")
FILES = ("track-24-restoreweb", "track-24-quietweb", "track-24-loseweb")
DONE = t.ROOT / "restore-web.json"
TOKENS = (
    "8210a870a4870aa6917346078c5a168fac4bca9e07ba26de4b8c24045ddc3e26",
    "631bc0a1a7e316fbf78bc9fee381a6707b1e50f43020db7c5897d9d70836d304",
)
WEB = (1488, 116082)


def config():
    inputs = {k: d.checked(k) for k in (FIT, RAW)}
    if inputs[FIT]["indices"] != inputs[RAW]["indices"]:
        raise ValueError("Different channel selection")
    return {
        **t.spec(24),
        "restore_web": 1,
        "inputs": {k: v["sha256"] for k, v in inputs.items()},
        "indices": digest(inputs[FIT]["indices"]),
        "commands": list(WEB),
        "panels": list(TOKENS),
        "premises": x.PANELS["repeat"][2],
    }


def questions():
    import card_order_fit as f
    import gate_trial as g

    cat = read(f.e.SNAPSHOT)
    train = []
    for i, (case, distractors, _, _) in enumerate(f.lessons()):
        names = [case["name"], distractors[1]]
        if (i // 2) % 2:
            names.reverse()
        for seen in (None, case["month"]):
            q = {**case, "others": names, "observation": seen}
            train.append(g.h.x.render(q, [], cat, f.e.task))
    source = read(g.h.x.h.SNAPSHOT)
    trial = sorted(
        [q for q in g.panel() if q["condition"] in ("card", "reading")],
        key=lambda q: (q["name"], q["above"], q["condition"]),
    )
    for a, b in zip(trial[::2], trial[1::2], strict=True):
        if (
            a["observation"]
            or b["observation"] != b["month"]
            or any(a[k] != b[k] for k in ("month", "q", "others", "above"))
        ):
            raise ValueError("Unmatched independent evidence")
    if set(f.e.task.TOPICS) & set(g.book.TOPICS) or set(cat) & set(source):
        raise ValueError("Overlap in catalogs")
    repeat = [g.render(q, [], source) for q in trial]
    if len(train) != 48 or len(repeat) != 48 or len(set(train + repeat)) != 96:
        raise ValueError("Missing or duplicate prompts")
    return train, repeat


def batches(tok, device):
    import torch

    import portable_reasoning as pr

    result = []
    if [tok.decode([j]) for j in WEB] != [" W", "WEB"]:
        raise ValueError("Changed command starts")
    for ps, signature in zip(questions(), TOKENS, strict=True):
        seq = pr.tokenize(tok, ps)["direct"]
        if digest(seq) != signature or any(
            len(a) >= len(b) for a, b in zip(seq[::2], seq[1::2], strict=True)
        ):
            raise ValueError("Incorrect evidence prompts")
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(v, device=device) for v in seq],
            batch_first=True,
            padding_value=tok.pad_token_id,
        )
        result.append(
            (
                ids,
                (
                    torch.arange(len(seq), device=device),
                    ids.new_tensor([len(v) - 1 for v in seq]),
                ),
            )
        )
    return result


def measure(logits, web=WEB):
    import torch

    values = logits.float().clone()
    best = values[:, list(web)].amax(1)
    first = values.argmax(1)
    values[:, list(web)] = -torch.inf
    return {
        "margin": (best - values.amax(1)).tolist(),
        "start": torch.isin(first, first.new_tensor(web)).tolist(),
    }


def compare(base, trial):
    delta = [b - a for a, b in zip(base["margin"], trial["margin"], strict=True)]
    missing, seen = mean(delta[::2]), mean(delta[1::2])
    return missing, seen, missing - max(0, seen)


def select(panel, bounds=x.RANGES):
    scores = {
        int(i): compare(panel["base"], z["all"])[2] for i, z in panel["layers"].items()
    }
    picks, quiet = [], []
    for low, high in bounds:
        best = max(range(low, high), key=scores.get)
        control = min(
            (i for i in range(low, high) if i != best), key=lambda i: abs(scores[i])
        )
        picks.append(best)
        quiet.append(control)
    return picks, quiet


def plan(discover):
    best, quiet = select(discover)
    return dict(
        zip(FILES, ((FIT, RAW, best), (FIT, RAW, quiet), (RAW, FIT, best)), strict=True)
    )


def condition(matrix, pos=None):
    import torch.nn.functional as F

    def hook(module, args, out):
        candidate = F.linear(args[0], matrix, module.bias)
        if pos is None:
            return candidate
        new = out.clone()
        new[pos] = candidate[pos]
        return new

    return hook


def scan(
    engine, payload, weights, sites, *, last, readout=measure, intervention=condition
):
    import torch

    body = t.core.backbone_of(engine)
    cache, before = x.trace(body, payload)
    pos = payload[1]
    if not torch.equal(before, x.suffix(body, cache, pos, 0)):
        raise ValueError("Inconsistent cached baseline")
    layers = {}
    for i in sites:
        rows = {}
        for mode in ("all", "last") if last else ("all",):
            hook = intervention(weights[i], pos if mode == "last" else None)
            handle = body.layers[i].mlp.down_proj.register_forward_hook(hook)
            try:
                changed = x.suffix(body, cache, pos, i)
                if i == sites[len(sites) // 2] and not torch.equal(
                    changed, x.forward(body, payload)
                ):
                    raise ValueError("Changed intervention during replay")
                rows[mode] = readout(engine.model.lm_head(changed))
            finally:
                handle.remove()
        layers[str(i)] = rows
        print(
            "Replay" if last else "Selection",
            i,
            len(layers),
            "/",
            len(sites),
            flush=True,
        )
    if not torch.equal(before, x.forward(body, payload)):
        raise ValueError("Projection rollback failed")
    return {"base": readout(engine.model.lm_head(before)), "layers": layers}


def matrices(gg, k):
    import bit_tensors

    reader, down = x.packed(gg, k)
    entries = {v.name: v for v in reader.tensors}
    return [
        [bit_tensors.decode(entries[name], "cuda") for name in t.b.f.o.names(i)]
        for i in range(len(down))
    ]


def experiment(
    engine, gg, cfg, *, prepare=batches, readout=measure, interventions=plan
):
    import torch

    import bit_tensors

    discovery, repeat = prepare(engine.tok, "cuda")
    premise = x.panels(engine.tok, "cuda")["repeat"]
    body = t.core.backbone_of(engine)
    original = x.forward(body, premise)
    reference = x.differences(original)
    models = {k: matrices(gg, k) for k in (FIT, RAW)}
    if any(
        not torch.equal(a[j], b[j])
        for a, b in zip(models[FIT], models[RAW], strict=True)
        for j in (0, 1)
    ):
        raise ValueError("Changed incoming channels")
    layers = body.layers

    def install(weights):
        for layer, w in zip(layers, weights, strict=True):
            t.core.assign(layer, w)

    def observe(k):
        output = x.forward(body, repeat)
        hidden = x.forward(body, premise)
        return (output, hidden), {
            "sha256": cfg["inputs"].get(k),
            "test": readout(engine.model.lm_head(output)),
            "losses": x.losses(hidden, reference),
        }

    files = {}
    with t.rollback(engine):
        install(models[FIT])
        donor = [w[2] for w in models[RAW]]
        first = scan(
            engine, discovery, donor, list(range(t.b.f.N)), last=False, readout=readout
        )
        edits = interventions(first)
        print("Fixed choices", select(first), flush=True)
        sites = sorted(i for group in select(first) for i in group)
        second = scan(engine, repeat, donor, sites, last=True, readout=readout)
        for src in (FIT, RAW):
            install(models[src])
            baseline, files[src] = observe(src)
            if files[src]["losses"] != d.checked(src)["losses"]:
                raise ValueError("Different premise replay")
            for k, (base, other, indices) in edits.items():
                if base != src:
                    continue
                with ExitStack() as stack:
                    for i in indices:
                        handle = layers[i].mlp.down_proj.register_forward_hook(
                            condition(models[other][i][2])
                        )
                        stack.callback(handle.remove)
                    expected, _ = observe(k)
                sha = x.export(
                    gg, base, other, k, indices, cfg, single=len(indices) == 1
                )
                # Export verifies every other byte against the recipient.
                _, down = x.packed(gg, k)
                with t.rollback(engine):
                    for i in indices:
                        w = bit_tensors.decode(down[i], "cuda")
                        if not torch.equal(w, models[other][i][2]):
                            raise ValueError("Wrong donor projection")
                        t.core.assign(layers[i], (*models[base][i][:2], w))
                    replay, data = observe(k)
                for a, b in zip(expected, replay, strict=True):
                    if not torch.equal(a, b):
                        raise ValueError("Reload did not reproduce intervention")
                files[k] = {
                    **data,
                    "sha256": sha,
                    "base": base,
                    "donor": other,
                    "layers": indices,
                }
                print("Verified", k, indices, flush=True)
            restored, _ = observe(src)
            if any(
                not torch.equal(a, b) for a, b in zip(baseline, restored, strict=True)
            ):
                raise ValueError("Changed baseline")
    if not torch.equal(original, x.forward(body, premise)):
        raise ValueError("Intact model changed")
    return {
        "discover": first,
        "repeat": second,
        "files": files,
        "energy": reference.square().sum(1).tolist(),
    }


def validate_measure(v):
    if len(v["margin"]) != 48 or any(
        not math.isfinite(m)
        or type(s) is not bool
        or (m > 0 and not s)
        or (m < 0 and s)
        for m, s in zip(v["margin"], v["start"], strict=True)
    ):
        raise ValueError("Invalid start measurements")


def validate(cfg, data, *, interventions=plan, check_readout=validate_measure):
    first, second = data["discover"], data["repeat"]
    for panel, fields in ((first, {"all"}), (second, {"all", "last"})):
        check_readout(panel["base"])
        for values in panel["layers"].values():
            if set(values) != fields:
                raise ValueError("Incomplete site controls")
            for v in values.values():
                check_readout(v)
    if set(first["layers"]) != {str(i) for i in range(t.b.f.N)}:
        raise ValueError("Incomplete discovery")
    if set(second["layers"]) != {str(i) for group in select(first) for i in group}:
        raise ValueError("Different replication sites")
    files = data["files"]
    edits = interventions(first)
    if (
        set(files) != {FIT, RAW, *edits}
        or len({v["sha256"] for v in files.values()}) != len(files)
        or files[FIT]["test"] != second["base"]
    ):
        raise ValueError("Wrong deployment set")
    if data["energy"] != d.checked(FIT)["energy"]:
        raise ValueError("Changed reasoning controls")
    for k, info in files.items():
        check_readout(info["test"])
        x.error(data, info["losses"])
        if len(info["sha256"]) != 64 or t.path(k).stat().st_size != cfg["bytes"]:
            raise ValueError("Wrong deployment layout")
        if k in edits:
            if (info["base"], info["donor"], info["layers"]) != edits[k]:
                raise ValueError("Changed layer choice")
        elif (
            info["sha256"] != cfg["inputs"][k]
            or info["losses"] != d.checked(k)["losses"]
        ):
            raise ValueError("Changed comparison")


def verified(*, marker=DONE, spec=config, check=validate):
    from trained_order import source_snapshot

    # The recipient and donor share one ancestor. Verify it again on exit.
    with source_snapshot():
        cfg = spec()
        doc = read(marker)
        if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
            raise ValueError("Incorrect restoration record")
        check(cfg, doc["data"])
        return cfg, doc["data"]


def checked(k):
    if k not in FILES:
        raise ValueError("Unknown restoration")
    cfg, data = verified()
    return {**cfg, **data["files"][k]}


def job():
    from campaign import Work

    return Work(
        "restore-web-scan",
        DONE,
        ("./torch-run", "restore_web.py"),
        (d.marker(FIT), d.marker(RAW)),
    )


def run(*, marker=DONE, spec=config, check=validate, **options):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = spec()
    parent = t.b.o.path(t.b.SOURCE)
    if checksum(parent) != cfg["parent"] or any(
        checksum(t.path(k)) != sha for k, sha in cfg["inputs"].items()
    ):
        raise ValueError("Changed source files")
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg, cfg, **options)
    if (
        spec() != cfg
        or checksum(parent) != cfg["parent"]
        or any(checksum(t.path(k)) != v["sha256"] for k, v in data["files"].items())
    ):
        raise ValueError("Changed files after reload")
    check(cfg, data)
    write(marker, {"config": cfg, "data": data, "digest": digest(data)})
    verified(marker=marker, spec=spec, check=check)


if __name__ == "__main__":
    run()
