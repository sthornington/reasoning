"""Trace response differences when moving channel gains into stored weights."""

import math
from contextlib import ExitStack

import channel_amplitude as a
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

m, j, t, x = a.m, a.j, a.t, a.x
DONE = j.ROOT / "amplitude-drift.json"
STAGES = ("activation", "up", "fold", "packed")
PAIRS = {
    "Across gate": (0, 1),
    "Across multiplication": (1, 2),
    "Stored scales": (2, 3),
    "Full difference": (0, 3),
}


def config():
    cfg, prior = a.config()
    deployed = a.checked()
    return (
        {
            **cfg,
            "drift": 1,
            "amplitudes": read(a.DONE)["digest"],
            "stages": list(STAGES),
        },
        prior,
        deployed,
    )


def trace(body, batch, stage=None, *, gains=None, weights=None):
    """Return the hidden state at the last prompt position after each decoder layer."""
    import torch
    import torch.nn.functional as F

    if stage not in (None, *STAGES):
        raise ValueError("Unknown intervention")
    if stage is not None and (gains is None or len(gains) != len(body.layers)):
        raise ValueError("Missing channel factors")
    if stage == "packed" and (weights is None or len(weights) != len(body.layers)):
        raise ValueError("Missing stored rows")
    states = []

    def record(module, args, out):
        states.append(out[batch[1]])

    def before(gain):
        def apply(module, args):
            return ((args[0].float() * gain).to(args[0].dtype),)

        return apply

    def change(gain, up):
        def apply(module, args, out):
            if stage == "up":
                return (out.float() * gain).to(out.dtype)
            matrix = (
                up
                if stage == "packed"
                else (module.weight.float() * gain[:, None]).to(module.weight)
            )
            return F.linear(args[0], matrix)

        return apply

    with ExitStack() as stack:
        for i, layer in enumerate(body.layers):
            stack.callback(layer.register_forward_hook(record).remove)
            if stage == "activation":
                stack.callback(
                    layer.mlp.down_proj.register_forward_pre_hook(
                        before(gains[i])
                    ).remove
                )
            elif stage:
                up = weights[i][1] if stage == "packed" else None
                stack.callback(
                    layer.mlp.up_proj.register_forward_hook(change(gains[i], up)).remove
                )
        states.append(x.forward(body, batch))
    if len(states) != len(body.layers) + 1:
        raise ValueError("Incomplete trace")
    return torch.stack(states)


def compare(paths, energy):
    if len(paths) != len(STAGES) or len(paths[0]) != len(energy):
        raise ValueError("Incomplete stage sequences")
    return {
        key: [
            x.error({"energy": e}, x.losses(left, x.differences(right)))
            for e, left, right in zip(energy, paths[i], paths[k], strict=True)
        ]
        for key, (i, k) in PAIRS.items()
    }


def replay(body, batch, gains, weights, intact, base, energy, saved):
    import torch

    expected = x.differences(intact[-1])
    paths = []
    for stage in STAGES:
        path = trace(body, batch, stage, gains=gains, weights=weights)
        paths.append(path)
        if not torch.equal(trace(body, batch), base):
            raise ValueError("Activation rollback changed")
    if (
        x.losses(paths[0][-1], expected) != saved["activation"]
        or x.losses(paths[3][-1], expected) != saved["losses"]
        or x.losses(paths[3][-1], x.differences(paths[0][-1])) != saved["rounding"]
    ):
        raise ValueError("Failed to reproduce endpoints")
    return compare(paths, energy)


def experiment(engine, gg, cfg, prior, deployed):
    import torch

    def tensors(key):
        return {v.name: v for v in gg.GGUFReader(str(m.path(key))).tensors}

    body = t.core.backbone_of(engine)
    wide = t.core.remember(engine)
    cut = m.decode(gg, a.BASE)
    keep = torch.tensor(prior["files"][a.BASE]["indices"], device="cuda")
    gains, _ = a.fit(engine, keep, wide, cut)
    original = tensors(a.BASE)
    for k, factors in gains.items():
        book = tensors(k)
        count = 0
        for i, gain in enumerate(factors):
            name = m.f.o.names(i)[1]
            count += a.verify_codes(
                original[name].data, book[name].data, gain.numpy(), m.f.HIDDEN
            )
        if count != deployed["files"][k]["fields"]:
            raise ValueError("Changed scale field count")
    batch = x.panels(engine.tok, "cuda")["repeat"]
    intact = trace(body, batch)
    energy = [x.differences(v).square().sum(1).tolist() for v in intact]
    if energy[-1] != prior["energy"] or any(sum(e) <= 0 for e in energy):
        raise ValueError("Different intact state")
    rows = {}
    with t.rollback(engine):
        t.core.restore(engine, cut)
        base = trace(body, batch)
        ones = torch.ones_like(gains[a.PAIRED], device="cuda")
        if not torch.equal(base, trace(body, batch, "activation", gains=ones)):
            raise ValueError("No-op changed activation")
        if x.losses(base[-1], x.differences(intact[-1])) != deployed["cut"]:
            raise ValueError("Different starting cut")
        for k, values in gains.items():
            rows[k] = replay(
                body,
                batch,
                values.cuda(),
                m.decode(gg, k),
                intact,
                base,
                energy,
                deployed["files"][k],
            )
            print("Traced", k, flush=True)
    if not torch.equal(trace(body, batch), intact):
        raise ValueError("Failed to restore intact student")
    return rows


def validate(rows, deployed):
    if set(rows) != set(m.AMPLITUDE):
        raise ValueError("Incomplete recovery")
    for k, tests in rows.items():
        if set(tests) != set(PAIRS) or any(
            len(v) != m.COUNT + 1 or any(not 0 <= q < math.inf for q in v)
            for v in tests.values()
        ):
            raise ValueError("Invalid depth or error")
        if tests["Full difference"][-1] != x.error(
            deployed, deployed["files"][k]["rounding"]
        ):
            raise ValueError("Different final disagreement")


def checked():
    cfg, _, deployed = config()
    doc = read(DONE)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed numerical trace")
    validate(doc["data"], deployed)
    return doc["data"]


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg, prior, deployed = config()

    def verify():
        files = {
            **{k: v["sha256"] for k, v in deployed["files"].items()},
            a.BASE: cfg["cut"],
        }
        if m.checksum(j.b.o.path(j.b.SOURCE)) != cfg["parent"] or any(
            m.checksum(m.path(k)) != v for k, v in files.items()
        ):
            raise ValueError("Changed weights")

    verify()
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg, cfg, prior, deployed)
    verify()
    if config()[0] != cfg:
        raise ValueError("Inputs changed during rerun")
    validate(data, deployed)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def job():
    from campaign import Work

    return Work("channel-drift", DONE, ("./torch-run", "channel_drift.py"), (a.DONE,))


def report():
    if not DONE.exists():
        return []
    rows = []
    for k, tests in checked().items():
        for name, v in tests.items():
            rows.append(
                row(
                    m.ALL[k],
                    name,
                    *(f"{v[i]:.5f}" for i in (0, 4, 7, 12, 17, 21, 25, 26)),
                )
            )
    return [
        "### Where does the response start to diverge?",
        "",
        "The [stage replay](ACTIVATIONS.md#where-do-the-scaled-activations-and-stored-weights-diverge) moves the gain from the down input to the up output, then into the BF16 matrix and finally into the packed GGUF. Full difference compares the first and last stages. Each value divides disagreement on 32 premise changes by the intact change at that depth. Final includes normalization. Stage differences can cancel or compound.",
        "",
        "| File | Operation | 0 | 4 | 7 | 12 | 17 | 21 | 25 | Final |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run()
