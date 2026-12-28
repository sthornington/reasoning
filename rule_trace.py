"""Test whether a teacher-trained update uses rule, clue or joint variation."""

import math
from contextlib import ExitStack, contextmanager

import rule_product as product
import rule_split as split
from inquiry import write
from skills_probe import digest
from width_study import read

r, s, f = split.r, split.s, split.f
DONE = r.ROOT / "trace.json"
SIGNS = {
    "constant": (1, 1, 1, 1),
    "rule": (1, -1, 1, -1),
    "clues": (1, 1, -1, -1),
    "interaction": (1, -1, -1, 1),
}
MODES = ("full", *SIGNS, "decision")


def configuration():
    models = {k: f.checked(k) for k in r.FILES} | split.checked()["files"]
    return {
        "source": s.config(),
        "version": 2,
        "baseline": digest(s.checked()),
        "contrasts": digest(SIGNS),
        "adapters": {k: v["sha256"] for k, v in models.items()},
    }, models


def remove(values, mode):
    """Subtract a frozen component without propagating a change between families."""
    if values.ndim != 2 or not len(values) or len(values) % 4:
        raise ValueError("Expected complete four-way contrasts")
    if mode == "full":
        return values
    if mode == "decision":
        return values.new_zeros(values.shape)
    if mode not in SIGNS:
        raise ValueError("Unknown component")
    x = values.float().view(-1, 4, values.size(-1))
    sign = x.new_tensor(SIGNS[mode])[None, :, None]
    projection = (x * sign).mean(dim=1, keepdim=True) * sign
    return (x - projection).reshape_as(values).to(values)


def approximation(inputs, params):
    """Local response error with identical inputs across all four operators."""
    if len(inputs) % 8 or not len(inputs):
        raise ValueError("Incomplete task pairs")
    terms = split.interaction(inputs.cpu().double(), [len(inputs) // 4])
    out = {}
    for k, (a, b) in params.items():
        out[k] = (terms @ a.cpu().double().T) @ b.cpu().double().T
    full = out[split.PARENT]
    return {
        k: v.square().sum(1).tolist()
        for k, v in {
            "base": full,
            **{key: full - out[key] for key in r.REDUCED},
        }.items()
    }


@contextmanager
def replay(body, sites, pairs, pos, saved, mode, states=None):
    """Capture on the first traversal. Clamp only the decision position on replay."""

    def make(i, pair):
        def hook(module, args, out):
            delta = f.dl.adapter(args[0], *pair)
            if mode is None:
                if i in saved:
                    raise ValueError("Duplicate layer")
                saved[i] = delta[pos].clone()
                if states is not None:
                    states[i] = args[0][pos].clone()
            else:
                delta[pos] = remove(saved[i], mode)
            return out + delta

        return hook

    with ExitStack() as stack:
        for i, pair in zip(sites, pairs, strict=True):
            proj = body.layers[i].mlp.down_proj
            stack.callback(proj.register_forward_hook(make(i, pair)).remove)
        yield


def compare(engine, body, inputs, labels, sites, params, states=None):
    import torch

    with f.install(body, sites, params):
        full = s.x.forward(body, inputs)
    saved = {}
    with replay(body, sites, params, inputs[1], saved, None, states):
        seen = s.x.forward(body, inputs)
    if not torch.equal(seen, full) or list(saved) != sites:
        raise ValueError("Changed adapter capture")
    values = {}
    for mode in MODES:
        with replay(body, sites, params, inputs[1], saved, mode):
            hidden = s.x.forward(body, inputs)
            if mode == "full" and not torch.equal(hidden, full):
                raise ValueError("Changed adapter replay")
            values[mode] = product.margins(engine, hidden, labels)
    return values


def experiment(engine, gg, body, models):
    import torch

    params = {k: split.load(gg, k, v, "cuda") for k, v in models.items()}
    data, geometry = {}, {}
    for panel in s.SPLITS:
        inputs, labels = s.payload(engine.tok, panel, "cuda")
        before = s.x.forward(body, inputs)
        base = product.margins(engine, before, labels)
        data[panel] = {"base": {"full": base}}
        for k, pair in params.items():
            sites = models[k]["layers"]
            if k in r.FILES:
                states = {} if k == split.PARENT else None
                scores = compare(engine, body, inputs, labels, sites, pair, states)
                if states is not None:
                    geometry[panel] = {
                        str(i): approximation(
                            states[i],
                            {name: params[name][j] for name in (k, *r.REDUCED)},
                        )
                        for j, i in enumerate(sites)
                    }
            else:
                with f.install(body, sites, pair):
                    scores = {
                        "full": product.margins(
                            engine, s.x.forward(body, inputs), labels
                        )
                    }
            if not torch.equal(before, s.x.forward(body, inputs)):
                raise ValueError("Adapter rollback failed")
            data[panel][k] = scores
            print(panel, k, "verified", flush=True)
    return {"scores": data, "geometry": geometry}


def validate(result):
    data, geometry = result["scores"], result["geometry"]
    if set(data) != set(s.SPLITS) or set(geometry) != set(data):
        raise ValueError("Incomplete panels")
    prior = s.checked()
    if data["replication"]["base"]["full"] != prior[r.BASE]["base"]:
        raise ValueError("Prior baseline changed")
    expected = set(map(str, s.select(prior["discovery"])[0]))
    for panel, layers in geometry.items():
        if set(layers) != expected:
            raise ValueError("Wrong projected sites")
        for values in layers.values():
            if (
                set(values) != {"base", *r.REDUCED}
                or any(
                    len(v) != 2 * r.SIZES[panel]
                    or not all(0 <= x < math.inf for x in v)
                    for v in values.values()
                )
                or any(sum(values["base"][i::2]) <= 0 for i in (0, 1))
            ):
                raise ValueError("Bad interaction energy")
    for panel, entries in data.items():
        if set(entries) != {"base", *r.ADAPTERS}:
            raise ValueError("Missing model")
        for k, scores in entries.items():
            if set(scores) != (set(MODES) if k in r.FILES else {"full"}):
                raise ValueError("Incorrect contrasts")
            if any(
                len(v) != r.SIZES[panel] * 8 or not all(map(math.isfinite, v))
                for v in scores.values()
            ):
                raise ValueError("Unaligned scores")


def checked():
    cfg, _ = configuration()
    doc = read(DONE)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed diagnostic")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "rule-interaction-trace",
        DONE,
        ("./torch-run", "rule_trace.py"),
        (s.DONE, split.DONE, *(f.marker(k) for k in r.FILES)),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, models = configuration()
    s.check_files(cfg["source"])
    with (
        torch.no_grad(),
        card_focus.deployed(s.t.b.SOURCE) as (engine, gg),
        s.recipient(engine, gg) as body,
    ):
        data = experiment(engine, gg, body, models)
    s.check_files(cfg["source"])
    if cfg != configuration()[0]:
        raise ValueError("Source changed")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
