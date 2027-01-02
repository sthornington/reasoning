"""Freeze the activation inputs to the final teacher edit before any GGUF rounding."""

from functools import cache
from pathlib import Path

import dense_reasoning_native_inputs as native
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
b, test = native.b, native.test
r, fit = test.r, test.fit
ROOT = native.ROOT / "lattice"
DONE = ROOT / "traces.json"
DATA = ROOT / "reference.bf16"
SPLITS = (744, 48, 48)


@cache
def config():
    test.checked()
    native.checked()
    return {
        "driver": checksum(SCRIPT),
        "direct": read(native.DONE)["digest"],
        "columns": read(test.DONE)["digest"],
        "source": b.SOURCES[b.SMALL],
        "steps": list(SPLITS),
        "width": r.WIDTH,
    }


def checked(file=None):
    doc = b.ref.STORE.load(file or DONE, config())
    if (
        set(doc) != {"trace", "weight"}
        or DATA.stat().st_size != sum(SPLITS) * r.WIDTH * 2
        or doc["trace"] != checksum(DATA)
        or len(doc["weight"]) != 64
    ):
        raise ValueError("Invalid calibration trace")
    return doc


def collect(engine):
    import hashlib

    import torch

    body = r.network(engine)
    projection = body.layers[fit.SITE].mlp.down_proj

    def raw(x):
        return (
            x.detach().bfloat16().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        )

    weight = hashlib.sha256(raw(projection.weight)).hexdigest()
    tokens = fit.tokens.encoded(engine.tok)
    x, h, y, _ = fit.stream(body, engine.tok, tokens, {})
    base = fit.pieces(
        fit.losses(h, y, engine.model.lm_head.weight, body.norm)[0],
        y,
        engine.tok.eos_token_id,
    )
    if base != fit.checked()["base"]:
        raise ValueError("Changed teacher prefixes")
    rows = [x]
    calls = []

    def capture(module, args):
        calls.append(args[0][:, -1].detach().clone())

    hook = projection.register_forward_pre_hook(capture)
    try:
        scores = fit.edit.margins(engine)
    finally:
        hook.remove()
    if any(scores[s] != r.checked()[s]["base"] for s in (r.VERIFY, r.REPEAT)):
        raise ValueError("Changed reference responses")
    captured = torch.cat(calls)
    if captured.shape != (96, r.WIDTH):
        raise ValueError("Incomplete diagnostic activation inputs")
    rows.extend(captured.float().chunk(2))
    if (
        fit.edit.margins(engine) != scores
        or hashlib.sha256(raw(projection.weight)).hexdigest() != weight
        or tuple(map(len, rows)) != SPLITS
        or not torch.isfinite(torch.cat(rows)).all()
    ):
        raise ValueError("Changed model after observation")
    payload = raw(torch.cat(rows))
    ROOT.mkdir(exist_ok=True, parents=True)
    partial = DATA.with_suffix(".partial")
    partial.write_bytes(payload)
    partial.replace(DATA)
    b.ref.STORE.save(
        DONE,
        config(),
        {"weight": weight, "trace": hashlib.sha256(payload).hexdigest()},
        checked,
    )


def job():
    from campaign import Work

    return Work(
        "reasoning-lattice-trace",
        DONE,
        ("./torch-run", SCRIPT.name),
        (test.DONE, native.DONE),
    )


if __name__ == "__main__":
    import torch

    from route_revision import report_identifiers
    from rule_cross import signature

    with report_identifiers(), torch.no_grad():
        torch.set_num_threads(3)
        config()
        if not DONE.exists():
            if signature(b.SMALL) != b.SOURCES[b.SMALL]:
                raise ValueError("Unexpected reference")
            collect(b.infer.Student(direct=True))
        checked()
        print("Verified last projection inputs", SPLITS, flush=True)
