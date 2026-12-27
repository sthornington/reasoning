"""Measure the actual projection inputs for a storage-matched, full-width GGUF."""

import random
import struct
from pathlib import Path

from binding_portable import checksum
from core_calibration import packed
from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint
from inquiry import ROOT, write
from matched_width import name
from reasoning_guard import ORIGINALS
from route_transfer import load_checked
from skills_probe import LAB, digest
from trace_width import encode, generate, questions
from width_study import read

SOURCE = name("wide")
FOLDER = LAB / SOURCE / "portable"
BASE = ROOT / "precision-budget"
MARKER = BASE / "calibration.json"
BUDGET = 1255136160
SEED = 204860
KINDS = ("aligned", "shuffled")
PROJECTIONS = {
    "attn_q": ("self_attn", "q_proj", 3072),
    "attn_k": ("self_attn", "k_proj", 3072),
    "attn_v": ("self_attn", "v_proj", 3072),
    "attn_output": ("self_attn", "o_proj", 4096),
    "ffn_up": ("mlp", "up_proj", 3072),
    "ffn_gate": ("mlp", "gate_proj", 3072),
    "ffn_down": ("mlp", "down_proj", 9216),
}


def inventory():
    return {
        f"blk.{i}.{kind}.weight": v[-1]
        for i in range(26)
        for kind, v in PROJECTIONS.items()
    }


def inputs():
    return [q for i, q in enumerate(questions("fit")) if i % 32 < 8]


def matrix(kind):
    if kind not in KINDS:
        raise ValueError("Unknown importance arm")
    return BASE / (kind + ".dat")


def spec():
    model = read(LAB / SOURCE / "confirmed.json")
    if model["backbone"] != ORIGINALS["wide"][1]:
        raise ValueError("Changed full model")
    return {
        "source": model["model"],
        "seed": SEED,
        "questions": digest(inputs()),
        "blocks": 64,
        "limit": 96,
        "maps": digest(inventory()),
        "version": 1,
    }


def save(path, values, shuffle):
    """Legacy llama-quantize format. Each entry already holds one mean."""
    import numpy as np

    if set(values) != set(inventory()):
        raise ValueError("Missing projection")
    rng = random.Random(SEED)
    tmp = Path(path).with_suffix(".partial")
    with tmp.open("wb") as out:
        out.write(struct.pack("<i", len(values)))
        for key, n in inventory().items():
            data = np.asarray(values[key], dtype="<f4")
            if (
                data.shape != (n,)
                or not np.all(np.isfinite(data))
                or np.min(data) < 0
                or not np.max(data) > 0
            ):
                raise ValueError("Invalid importance")
            if shuffle:
                data = data[rng.sample(range(n), n)]
            label = key.encode()
            out.write(struct.pack("<i", len(label)) + label + struct.pack("<ii", 1, n))
            out.write(data.tobytes())
    tmp.replace(path)


def checked():
    record = read(MARKER)
    if (
        record["spec"] != spec()
        or not 16384 < record["positions"] < 50000
        or record["files"] != {k: checksum(matrix(k)) for k in KINDS}
        or len(set(record["files"].values())) != 2
    ):
        raise ValueError("Changed calibration")
    return record


def run():
    import torch

    meta = spec()
    engine, fp = load_checked(SOURCE)
    if fp != meta["source"] or len(layers_of(engine)) != 26:
        raise ValueError("Wrong calibration source")
    sums = {k: torch.zeros(n, device="cuda") for k, n in inventory().items()}

    def collect(ids, mask):
        hooks = []
        seen = set()

        def receiver(key):
            def record(module, args):
                x = args[0][mask]
                if key in seen or x.ndim != 2 or x.shape[1] != len(sums[key]):
                    raise ValueError("Unexpected input layout")
                sums[key].add_(x.float().square().sum(dim=0))
                seen.add(key)

            return record

        try:
            for i, layer in enumerate(layers_of(engine)):
                for kind, (block, proj, _) in PROJECTIONS.items():
                    module = getattr(getattr(layer, block), proj)
                    hooks.append(
                        module.register_forward_pre_hook(
                            receiver(f"blk.{i}.{kind}.weight")
                        )
                    )
            backbone_of(engine)(input_ids=ids, use_cache=False)
            if seen != sums.keys():
                raise ValueError("Incomplete activation pass")
        finally:
            for h in hooks:
                h.remove()

    count = 0
    with torch.inference_mode():
        for ids in packed(engine.tok, "fit", 64).to("cuda").split(8):
            collect(ids, torch.ones_like(ids, dtype=torch.bool))
            count += ids.numel()
        for query, extra in generate(engine, "calibrate", items=inputs(), limit=96):
            ids, n, k = encode(engine.tok, query, extra)
            mask = (
                torch.arange(ids.shape[1], device=ids.device)[None, :]
                < (n + k)[:, None]
            )
            collect(ids, mask)
            count += int(mask.sum())
        values = {key: (v / count).cpu().numpy() for key, v in sums.items()}
    if fingerprint(engine.model) != fp:
        raise ValueError("Changed calibration weights")
    BASE.mkdir(exist_ok=True, parents=True)
    for kind in KINDS:
        save(matrix(kind), values, kind == "shuffled")
    write(
        MARKER,
        {
            "spec": meta,
            "positions": count,
            "files": {k: checksum(matrix(k)) for k in KINDS},
        },
    )
    checked()
    print("Verified", count, "tokens", len(values), "projections", flush=True)


def job():
    from campaign import Work

    return Work(
        "precision-calibrate",
        MARKER,
        ("./torch-run", "bit_calibrate.py"),
        (LAB / SOURCE / "confirmed.json",),
    )


if __name__ == "__main__":
    run()
