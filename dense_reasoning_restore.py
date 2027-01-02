"""Restore every original BF16 text weight into the mixed-precision loader, then regenerate."""

import gc
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_reasoning_precision as z
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
b = z.b
MODE = b.DIRECT
ROOT = z.ROOT / "restore"
DONE = ROOT / "verified.json"


@cache
def cfg():
    return {
        "driver": checksum(SCRIPT),
        "reference": z.config(z.SENSITIVE, MODE),
        "file": read(z.marker(z.SENSITIVE, MODE))["digest"],
    }


@cache
def trial(s):
    m = isolated(b.ref)
    m.ROOT = ROOT / s
    m.panel = b.stage(b.SMALL, s).panel
    m.config = lambda mode: {**cfg(), "form": s, "mode": mode}
    return m


def matches():
    out = []
    for s in b.FORMS:
        new = trial(s).checked(MODE)
        prev = b.checked(b.SMALL, s, MODE)
        out.append(
            [
                sum(a == c for a, c in zip(new[1], prev[1], strict=True)),
                int(new[2] == prev[2]),
                sum(new[0][k] == v for k, v in prev[0].items()),
            ]
        )
    return out


def verified(file=None):
    info = b.ref.STORE.load(file or DONE, cfg())
    if info != matches():
        raise ValueError("Changed control outputs")
    return info


def run():
    import torch

    from rule_cross import signature

    torch.set_num_threads(3)
    if DONE.is_file():
        return verified()
    original = z.validated(z.SENSITIVE, MODE)
    with TemporaryDirectory(dir="/dev/shm") as folder:
        path = Path(folder)
        tokens = z.build(path, z.SENSITIVE)
        engine, info = z.reload(path, tokens)
    if info["model"] != original["model"] or signature(b.SMALL) != b.SOURCES[b.SMALL]:
        raise ValueError("Different checkpoint")
    base = b.infer.Student(direct=True)
    text = engine.model.model
    text.model.load_state_dict(
        base.model.model.language_model.state_dict(), strict=True
    )
    if text.lm_head.weight is not text.model.embed_tokens.weight or not torch.equal(
        text.lm_head.weight, base.model.lm_head.weight
    ):
        raise ValueError("Unexpected readout")
    for k, x in base.model.model.language_model.named_parameters():
        if not torch.equal(text.model.get_parameter(k), x):
            raise ValueError("Incomplete weight restoration")
    del base
    gc.collect()
    torch.cuda.empty_cache()
    for s in b.FORMS:
        m = trial(s)
        m.ROOT.mkdir(parents=True, exist_ok=True)
        m.run(MODE, engine)
        print(
            "Verified restoration run",
            s,
            sum(v[1] for v in m.checked(MODE)[0].values()),
            flush=True,
        )
    b.ref.STORE.save(DONE, cfg(), matches(), verified)
    return verified()


def job():
    from campaign import Work

    return Work(
        "reasoning-precision-restore",
        DONE,
        ("./torch-run", SCRIPT.name),
        (z.marker(z.SENSITIVE, MODE),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:]:
            raise ValueError("Unexpected arguments")
        print("Direct agreement", run())
