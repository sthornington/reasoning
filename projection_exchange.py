"""Select refitted FFN projections by exchanging their corrections within premise pairs."""

import argparse
import math
import shutil
from contextlib import ExitStack

import projection_refit as r
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t = r.t
RANGES = ((0, 6), (6, 13), (13, 19), (19, 26))
PANELS = {
    "discover": (
        736131,
        2,
        "c5d161e31fbd10cb01ccc5501ecafc40131ffe1b43379e9ee7ffa0c524e0a437",
    ),
    "repeat": (
        736191,
        4,
        "46724ba81df33a25035ad57afd7f6b8a34593421e1067df0f90fcb9c45148403",
    ),
}


def keys(n):
    return [f"track-{n}-{tag}" for tag in t.EXCHANGE]


def marker(n):
    return t.marker(n).with_name(f"exchange-{n}.json")


def sources(n):
    repacked, fitted, _ = r.keys(n)
    return r.pg.base(n), fitted, repacked


def config(n):
    return {
        **t.spec(n),
        "inputs": {k: t.checked(k)["sha256"] for k in sources(n)},
        "exchange_version": 1,
        "prompts": [v[2] for v in PANELS.values()],
    }


def panels(tok, device, specs=PANELS):
    import torch

    import stream_balance as s

    result = {}
    prompts = {q.prompt for q in s.fresh()}
    for label, (seed, count, pinned) in specs.items():
        cases = s.fresh(seed)
        req = [(s.s.live.pr.DIRECT, q.prompt) for q in cases]
        if any(q in prompts for _, q in req):
            raise ValueError("Overlapping prompt sets")
        prompts.update(q for _, q in req)
        all_ids = s.s.live.pr.tokenize(tok, req)["deliberating"]
        seq = [x for i in range(0, 128, 16) for x in all_ids[i : i + 2 * count]]
        if digest(seq) != pinned or any(
            a == b or len(a) != len(b) for a, b in zip(seq[::2], seq[1::2], strict=True)
        ):
            raise ValueError("Unaligned pair or changed prompt")
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x, device=device) for x in seq],
            batch_first=True,
            padding_value=tok.pad_token_id,
        )
        result[label] = (
            ids,
            (
                torch.arange(len(seq), device=device),
                ids.new_tensor([len(x) - 1 for x in seq]),
            ),
        )
    return result


def differences(hidden):
    if hidden.ndim != 2 or not len(hidden) or len(hidden) % 2:
        raise ValueError("Missing premise partner")
    return hidden[::2].float() - hidden[1::2].float()


def exchange(original, fitted):
    """Move only the correction. Keep each question's own original activation."""
    if original.shape != fitted.shape or original.ndim != 3 or len(original) % 2:
        raise ValueError("Unpaired activation corrections")
    delta = fitted.float() - original.float()
    other = delta.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
    return (original.float() + other).to(original.dtype)


def condition(weight, swap):
    import torch.nn.functional as F

    def replace(module, args, out):
        candidate = F.linear(args[0], weight, module.bias)
        return exchange(out, candidate) if swap else candidate

    return replace


def forward(body, payload):
    ids, pos = payload
    return body(input_ids=ids, use_cache=False).last_hidden_state[pos]


def trace(body, payload):
    """Store inputs for one unchanged pass, including positional and mask arguments."""
    cache = []

    def record(module, args, kwargs):
        if not args or "hidden_states" in kwargs:
            raise ValueError("Unexpected decoder layer arguments")
        cache.append((args, kwargs))

    with ExitStack() as stack:
        for layer in body.layers:
            stack.callback(
                layer.register_forward_pre_hook(record, with_kwargs=True).remove
            )
        baseline = forward(body, payload)
    if len(cache) != len(body.layers):
        raise ValueError("Missing layer input")
    return cache, baseline


def suffix(body, cache, pos, i):
    x = cache[i][0][0]
    for j in range(i, len(cache)):
        args, kw = cache[j]
        x = body.layers[j](x, *args[1:], **kw)
    return body.norm(x)[pos]


def losses(hidden, reference):
    return (differences(hidden) - reference).square().sum(1).tolist()


def screen(body, payload, reference, weights, sites):
    import torch

    cache, cut = trace(body, payload)
    pos = payload[1]
    if not torch.equal(suffix(body, cache, pos, 0), cut):
        raise ValueError("Different cached baseline")
    measured = {}
    for i in sites:
        rows = []
        proj = body.layers[i].mlp.down_proj
        for swap in (False, True):
            handle = proj.register_forward_hook(condition(weights[i], swap))
            try:
                trial = suffix(body, cache, pos, i)
                if i == sites[len(sites) // 2] and not torch.equal(
                    trial, forward(body, payload)
                ):
                    raise ValueError(
                        "Cached intervention did not reproduce a full pass"
                    )
                rows.append(losses(trial, reference))
            finally:
                handle.remove()
        measured[str(i)] = rows
        print("Screened", i, len(measured), "/", len(sites), flush=True)
    if not torch.equal(cut, forward(body, payload)):
        raise ValueError("Cut rollback failed")
    return {
        "energy": reference.square().sum(1).tolist(),
        "cut": losses(cut, reference),
        "layers": measured,
    }


def error(panel, loss):
    if len(loss) != len(panel["energy"]) or any(not 0 <= x < math.inf for x in loss):
        raise ValueError("Invalid paired losses")
    return math.sqrt(sum(loss) / sum(panel["energy"]))


def score(panel, i):
    own, other = [error(panel, z) for z in panel["layers"][str(i)]]
    return min(error(panel, panel["cut"]) - own, (other - own) * 0.5)


def select(panel, bounds=RANGES):
    chosen, quiet = [], []
    for a, b in bounds:
        best = max(range(a, b), key=lambda i: score(panel, i))
        control = min(
            (j for j in range(a, b) if j != best), key=lambda j: abs(score(panel, j))
        )
        chosen.append(best)
        quiet.append(control)
    return chosen, quiet


def packed(gg, k):
    reader = gg.GGUFReader(str(t.path(k)))
    tensors = {v.name: v for v in reader.tensors}
    return reader, [tensors[t.b.f.o.names(i)[-1]] for i in range(t.b.f.N)]


def export(gg, src, donor, dest, indices, cfg, *, single=False):
    """Copy one projection per required range. Verify every other byte."""
    import numpy as np

    original, base = packed(gg, src)
    _, replacement = packed(gg, donor)
    path = t.path(dest)
    tmp = path.with_suffix(".partial")
    bounds = ((0, t.b.f.N),) if single else RANGES
    if len(indices) != len(bounds) or any(
        j not in range(a, b) for j, (a, b) in zip(indices, bounds, strict=True)
    ):
        raise ValueError("Bad layer choices")
    shutil.copyfile(t.path(src), tmp)
    changes = []
    with tmp.open("r+b") as f:
        for i in indices:
            old, new = base[i], replacement[i]
            if (
                old.data_offset != new.data_offset
                or old.data.shape != new.data.shape
                or int(old.tensor_type) != t.b.f.Q3
                or old.tensor_type != new.tensor_type
                or np.array_equal(old.data, new.data)
            ):
                raise ValueError("Incompatible or unchanged donor")
            start = old.data_offset
            f.seek(start)
            changes.append((start, start + f.write(new.data.tobytes()), new))
    saved = gg.GGUFReader(str(tmp))
    if (
        len(saved.data) != len(original.data)
        or len(saved.data) != cfg["bytes"]
        or sum(int(v.n_elements) for v in saved.tensors) != cfg["parameters"]
    ):
        raise ValueError("Different file layout or parameter count")
    end = 0
    for a, b, v in sorted(changes):
        if (
            a < end
            or not np.array_equal(original.data[end:a], saved.data[end:a])
            or not np.array_equal(saved.data[a:b], v.data.reshape(-1))
        ):
            raise ValueError("Unrelated bytes changed or wrong matrix")
        end = b
    if not np.array_equal(original.data[end:], saved.data[end:]):
        raise ValueError("Trailing bytes changed")
    sha = checksum(tmp)
    if path.exists() and checksum(path) != sha:
        raise ValueError("Different previous export")
    tmp.replace(path)
    return sha


def plan(n, panel):
    selected, quiet = select(panel)
    _, fit, repack = sources(n)
    return dict(
        zip(keys(n), [(fit, selected), (fit, quiet), (repack, selected)], strict=True)
    )


def validate(n, cfg, results):
    first, second = results["discover"], results["repeat"]
    base, fit, _ = sources(n)
    edits = plan(n, first)
    for panel, count, sites in (
        (first, 16, range(26)),
        (second, 32, [i for group in select(first) for i in group]),
    ):
        if (
            len(panel["energy"]) != count
            or any(not 0 < x < math.inf for x in panel["energy"])
            or set(panel["layers"]) != {str(i) for i in sites}
        ):
            raise ValueError("Missing pairs or interventions")
        for i in sites:
            score(panel, i)
    files = results["files"]
    if set(files) != {base, fit, *edits} or len(
        {v["sha256"] for v in files.values()}
    ) != len(files):
        raise ValueError("Duplicate or missing files")
    for k, info in files.items():
        if t.path(k).stat().st_size != cfg["bytes"] or len(info["sha256"]) != 64:
            raise ValueError("Wrong size or hash")
        if k in edits:
            if (info["donor"], info["layers"]) != edits[k]:
                raise ValueError("Different selection")
        elif info["sha256"] != cfg["inputs"][k]:
            raise ValueError("Changed reference")
        error(second, info["losses"])
    if files[base]["losses"] != second["cut"]:
        raise ValueError("Changed original cut")


def checked(k):
    n, kind = t.role(k)
    if kind not in t.EXCHANGE:
        raise ValueError("Unknown exchange")
    doc = read(marker(n))
    cfg = config(n)
    if doc["config"] != cfg or digest(doc["results"]) != doc["digest"]:
        raise ValueError("Stale exchange")
    validate(n, cfg, doc["results"])
    return {**cfg, **doc["results"]["files"][k]}


def experiment(engine, gg, n, cfg):
    import torch

    import bit_tensors
    import writer_distill

    base, fit, repack = sources(n)
    drops = t.checked(base)["drop"]
    body = t.core.backbone_of(engine)
    sets = panels(engine.tok, "cuda")
    intact = {k: forward(body, p) for k, p in sets.items()}
    targets = {k: differences(z) for k, z in intact.items()}

    def decoded(k):
        return [bit_tensors.decode(v, "cuda") for v in packed(gg, k)[1]]

    with writer_distill.decoded(engine, gg, t.path(base), drops, True):
        fitted = decoded(fit)
        first = screen(
            body, sets["discover"], targets["discover"], fitted, list(range(t.b.f.N))
        )
        edits = plan(n, first)
        print("Locked", select(first), flush=True)
        second = screen(
            body,
            sets["repeat"],
            targets["repeat"],
            fitted,
            sorted([i for group in select(first) for i in group]),
        )
        files = {base: {"sha256": cfg["inputs"][base], "losses": second["cut"]}}
        repeat = sets["repeat"]
        before = forward(body, repeat)

        def replay(weights, indices):
            with t.rollback(engine) as original:
                for i in indices:
                    t.core.assign(body.layers[i], (*original[i][:2], weights[i]))
                value = forward(body, repeat)
            if not torch.equal(before, forward(body, repeat)):
                raise ValueError("Model restoration failed")
            return losses(value, targets["repeat"])

        files[fit] = {
            "sha256": cfg["inputs"][fit],
            "losses": replay(fitted, range(t.b.f.N)),
        }
        repacked = decoded(repack)
        for k, (donor, indices) in edits.items():
            sha = export(gg, base, donor, k, indices, cfg)
            from_disk = decoded(k)
            replacement = fitted if donor == fit else repacked
            for i, layer in enumerate(body.layers):
                expected = (
                    replacement[i] if i in indices else layer.mlp.down_proj.weight
                )
                if not torch.equal(expected, from_disk[i]):
                    raise ValueError("Different reloaded FFN")
            vals = replay(from_disk, range(t.b.f.N))
            files[k] = {
                "sha256": sha,
                "donor": donor,
                "layers": indices,
                "losses": vals,
            }
            print(k, indices, error(second, vals), flush=True)
    for name, payload in sets.items():
        if not torch.equal(intact[name], forward(body, payload)):
            raise ValueError("Intact replay failed")
    return {"discover": first, "repeat": second, "files": files}


def run(n):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(n)
    if (
        any(checksum(t.path(k)) != sha for k, sha in cfg["inputs"].items())
        or checksum(t.b.o.path(t.b.SOURCE)) != cfg["parent"]
    ):
        raise ValueError("Changed input")
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        results = experiment(engine, gg, n, cfg)
    validate(n, cfg, results)
    if config(n) != cfg or any(
        checksum(t.path(k)) != v["sha256"] for k, v in results["files"].items()
    ):
        raise ValueError("Files changed after replay")
    write(marker(n), {"config": cfg, "results": results, "digest": digest(results)})
    checked(keys(n)[0])


def job(n):
    from campaign import Work

    return Work(
        f"projection-exchange-{n}",
        marker(n),
        ("./torch-run", "projection_exchange.py", str(n)),
        (r.marker(n),),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("n", type=int, choices=t.WIDTHS)
    run(cli.parse_args().n)
