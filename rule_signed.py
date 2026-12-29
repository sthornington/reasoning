"""Change only the fitted gate after finding opposite signs in the clue swaps."""

import rule_invariant as inv
import rule_transplant as swaps
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

r, f, t, p = inv.r, inv.f, inv.t, inv.p
g, s = f.g, f.s
DONE = r.ROOT / "signed.json"
FILES = r.SIGNED
MINUS, PLUS = FILES


def config():
    cfg, _, rows, prior = f.config()
    ref = f.checked(f.BOTH)
    return (
        {
            **cfg,
            "signed": 1,
            "choices": list(FILES),
            "control": ref["sha256"],
            "selection": digest(prior["channels"]),
            "swaps": read(swaps.DONE)["digest"],
        },
        rows,
        prior["channels"],
    )


def directions(coeff):
    import torch

    if (
        coeff.ndim != 2
        or len(coeff) != len(r.NAMES) + 2
        or not torch.isfinite(coeff).all()
    ):
        raise ValueError("Unexpected fitted coefficients")
    return {
        k: torch.cat((coeff[:1] + sign * coeff[1:2], coeff[1:]))
        for k, sign in ((MINUS, -1), (PLUS, 1))
    }


def responses(body, inputs, ids):
    """Signed half-difference of the positive and negative preactivation copies."""
    records = []

    def capture(module, args, out):
        z = out[inputs[1]][:, ids].float()
        left, right = z.chunk(2, dim=1)
        records.append(((left - right) * 0.5).mean(1).tolist())

    h = body.layers[p.LAYER].mlp.gate_proj.register_forward_hook(capture)
    try:
        s.x.forward(body, inputs)
    finally:
        h.remove()
    if len(records) != 1:
        raise ValueError("Unexpected gate invocations")
    return records[0]


def experiment(engine, gg, body, cfg, rows, info):
    import torch

    import bit_tensors

    coeff = f.refit(engine, body, rows)[: len(r.NAMES) + 2]
    tokens = [
        engine.tok.encode(" " + name, add_special_tokens=False)[0] for name in r.NAMES
    ]
    columns = g.inverse(engine.model.lm_head.weight[tokens], body.norm.weight)
    original = t.core.remember(engine)[p.LAYER]
    ids = info["ids"]
    source = gg.GGUFReader(str(t.path(r.BASE)))
    ref = gg.GGUFReader(str(t.path(f.BOTH)))
    start = p.values(ref)[0].data_offset
    stride = t.b.f.HIDDEN // p.BLOCK * 144
    files = {}
    # Fix both complete files before loading any probe inputs.
    for k, factors in directions(coeff).items():
        change = g.edits(g.ONE, original, factors, columns, info)
        sha = p.pack(gg, source, t.path(k), info["block"], ids, change, cfg)
        inv.verify_bytes(
            ref.data, gg.GGUFReader(str(t.path(k))).data, start, stride, ids
        )
        files[k] = {"sha256": sha}

    def load(k):
        book = gg.GGUFReader(str(t.path(k)))
        return tuple(bit_tensors.decode(v, "cuda") for v in p.values(book))

    layer = body.layers[p.LAYER]
    panels = {
        label: swaps.payload(engine, panel) for label, panel in swaps.PANELS.items()
    }
    measured = swaps.checked()[f.BOTH]

    def baseline():
        return {
            k: g.margins(engine, s.x.forward(body, x), y)
            for k, (x, y) in panels.items()
        }

    before = baseline()
    reference = load(f.BOTH)
    gates = {}
    for k in (f.BOTH, *FILES):
        weights = load(k)
        if (
            not torch.equal(weights[1], reference[1])
            or not torch.equal(weights[2], reference[2])
            or torch.equal(weights[0], reference[0]) != (k == f.BOTH)
        ):
            raise ValueError("Gate edit affected other weights")
        with t.rollback(engine):
            t.core.assign(layer, weights)
            gates[k] = {
                label: responses(body, batch[0], ids) for label, batch in panels.items()
            }
            checks = (
                measured
                if k == f.BOTH
                else {
                    label: swaps.scan(engine, body, batch, ids)
                    for label, batch in panels.items()
                }
            )
            t.core.assign(layer, load(k))
            if baseline() != {label: v["Base"] for label, v in checks.items()}:
                raise ValueError("Different margins after reload")
            if k != f.BOTH:
                files[k]["swaps"] = checks
        if baseline() != before:
            raise ValueError("Gate rollback failed")
        print(k, "gate checked", flush=True)
    return {"files": files, "gates": gates}


def validate(cfg, data):
    import math

    files, gates = data["files"], data["gates"]
    if (
        set(files) != set(FILES)
        or set(gates) != {f.BOTH, *FILES}
        or len({cfg["control"]} | {v["sha256"] for v in files.values()}) != 3
    ):
        raise ValueError("Missing or repeated gate condition")
    checks = swaps.checked()
    for k, info in files.items():
        if len(info["sha256"]) != 64 or t.path(k).stat().st_size != cfg["bytes"]:
            raise ValueError("Incorrect signed file")
        swaps.validate({**checks, f.BOTH: info["swaps"]})
    for values in gates.values():
        if set(values) != set(swaps.PANELS) or any(
            len(x) != 96 or not all(map(math.isfinite, x)) for x in values.values()
        ):
            raise ValueError("Missing signed gate values")


def verified():
    cfg = config()[0]
    doc = read(DONE)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Signed comparison changed")
    validate(cfg, doc["data"])
    return cfg, doc["data"]


def checked(k):
    cfg, data = verified()
    return {**cfg, "sha256": data["files"][k]["sha256"]}


def job():
    from campaign import Work

    return Work(
        "rule-signed", DONE, ("./torch-run", "rule_signed.py"), (f.DONE, swaps.DONE)
    )


def run():
    import torch

    import card_focus

    cfg, rows, info = config()
    torch.set_num_threads(2)

    def check():
        s.check_files(cfg)
        if checksum(t.path(f.BOTH)) != cfg["control"]:
            raise ValueError("Changed reference edit")

    check()
    with (
        torch.no_grad(),
        card_focus.deployed(t.b.SOURCE) as (engine, gg),
        s.recipient(engine, gg) as body,
    ):
        data = experiment(engine, gg, body, cfg, rows, info)
    check()
    if config()[0] != cfg or any(
        checksum(t.path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Changed signed file")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    verified()


def split(values):
    from statistics import mean

    return (mean(values[::2]), mean(values[1::2]))


def diagnostics(v):
    delta = [x - y for x, y in zip(v["Base"], v["Reverse clues"]["Clues"], strict=True)]
    if len(delta) != 96:
        raise ValueError("Unexpected causal panel")
    return (
        *split(delta),
        sum(min(split(delta[i : i + 8])) > 0 for i in range(0, 96, 8)),
        sum(min(v["Base"][i : i + 8]) > 0 for i in range(0, 96, 8)),
    )


def report():
    if not DONE.exists():
        return []
    import signed_transfer

    cfg, data = verified()
    ref = swaps.checked()[f.BOTH]
    rows = []
    for panel in swaps.PANELS:
        for k in (f.BOTH, *FILES):
            scores = ref if k == f.BOTH else data["files"][k]["swaps"]
            a, b, good, perfect = diagnostics(scores[panel])
            rows.append(
                row(
                    panel,
                    r.MODELS[k],
                    *(f"{x:+.3f}" for x in (*split(data["gates"][k][panel]), a, b)),
                    good,
                    perfect,
                )
            )
    return [
        "### Does subtracting the second instruction repair the clue response?",
        "",
        f"The [signed gate test](ACTIVATIONS.md#can-a-signed-gate-remove-the-interference-under-three-true-statements) changes only 24 gate rows. Each file contains {cfg['parameters']:,} parameters in {cfg['bytes']:,} bytes. Gate reports the mean signed input to the paired activation channels. Drop measures how much replacing the clues with their opposite lowers the original winner’s margin. Both positive counts puzzles with positive mean drops under each instruction. Perfect requires the correct preference on all eight prompts before any swaps.",
        "",
        "| Panel | Model | Gate one | Gate three | Drop one | Drop three | Both positive /12 | Perfect /12 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *signed_transfer.matched(data, ref),
    ]


if __name__ == "__main__":
    run()
