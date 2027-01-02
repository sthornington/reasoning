"""Install decision contrasts directly into the deployed Q6_K projection."""

import math
import sys
import zlib
from functools import cache
from pathlib import Path

import dense_reasoning_choice_fit as f
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

d, c, r, p = f.d, f.c, f.r, f.p
e, b = c.e, c.b
MAIN, N, digest, patch = p.MAIN, p.N, p.digest, p.patch
SCRIPT = Path(__file__)
ROOT = c.ROOT
DONE = ROOT / "edits.json"
RANKS = ("consistent", "sensitive", "random")
TREATMENTS = ("decision", "response", "scrambled")
ARMS = tuple(f"{rank}-{kind}" for rank in RANKS for kind in TREATMENTS)


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown pairing arm")
    return ROOT / (arm + ".xor.z")


@cache
def config():
    c.checked()
    d.disjoint()
    return {
        "scripts": [checksum(k) for k in (SCRIPT, d.SCRIPT, f.SCRIPT)],
        "capture": read(c.DONE)["digest"],
        "parent": read(p.DONE)["digest"],
        "activation": p.config(),
        "arms": list(ARMS),
        "ridge": f.RIDGE,
        "margin": f.MARGIN,
        "cost": f.COST,
        "bound": f.BOUND,
        "seed": f.SEED,
    }


def checked(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    parent = p.checked()
    if (
        set(data) != {"source", "offset", "edits", "ids", "error", "original"}
        or data["source"] != parent["source"]
        or data["offset"] != parent["offset"]
        or set(data["edits"]) != set(ARMS)
        or set(data["ids"]) != set(RANKS)
        or not 0 <= data["error"] < 0.05
        or data["original"] != [679, 589, 32, 38]
    ):
        raise ValueError("Unexpected inventory or starting decisions")
    for ids in data["ids"].values():
        if (
            len(ids) != r.ACTIVE
            or len(set(ids)) != r.ACTIVE
            or any(type(v) != int or not 0 <= v < r.WIDTH for v in ids)
        ):
            raise ValueError("Unrecognized selection")
    for arm, item in data["edits"].items():
        if (
            set(item) != {"patch", "tensor", "moved", "norm", "before", "after"}
            or item["patch"] != checksum(path(arm))
            or len(item["tensor"]) != 64
            or not 0 < item["moved"] <= r.ACTIVE * p.W
            or not math.isfinite(item["norm"])
            or not 0 < item["norm"] < 100
            or any(
                len(item[k]) != 2
                or any(
                    type(n) != int or not 0 <= n <= m
                    for n, m in zip(item[k], (288, 144), strict=True)
                )
                for k in ("before", "after")
            )
        ):
            raise ValueError("Damaged choice model")
    return data


def counts(scores, legal, y, pairs):
    import numpy as np

    if not np.isfinite(scores).all():
        raise ValueError("Invalid computed logits")
    match = np.where(legal, scores, -np.inf).argmax(1) == y
    return [int(match[pairs].sum()), int(match[pairs].all(1).sum())]


def write_patch(arm, data, codes, scales, ids, x, delta):
    import numpy as np

    if (
        len(set(ids.tolist())) != r.ACTIVE
        or ids.shape != (r.ACTIVE,)
        or ids.min() < 0
        or ids.max() >= r.WIDTH
    ):
        raise ValueError("Invalid projection indices")
    step = scales[:, ids // 16]
    new = codes.copy()
    new[:, ids] = p.q6.refine(x, delta.astype(np.float32), step, codes[:, ids])
    packed = p.q6.replace(data, new)
    actual, steps = p.q6.extract(packed)
    if not np.array_equal(actual, new) or not np.array_equal(steps, scales):
        raise ValueError("Unintended change outside selected coefficients")
    change = (actual[:, ids] - codes[:, ids]) * step
    binary = zlib.compress((packed ^ data).tobytes(), 2)
    if (
        patch(data.tobytes(), binary) != packed.tobytes()
        or patch(packed.tobytes(), binary) != data.tobytes()
    ):
        raise ValueError("Failed patch restoration")
    tmp = path(arm).with_suffix(".partial")
    tmp.write_bytes(binary)
    tmp.replace(path(arm))
    return change, {
        "patch": digest(binary),
        "tensor": digest(packed),
        "norm": float(np.linalg.norm(change)),
        "moved": int(np.count_nonzero(change)),
    }


def fit():
    import numpy as np
    from transformers import AutoTokenizer

    if DONE.exists():
        return checked()
    cfg = config()
    parent = p.checked()
    target = p.read_tensor(MAIN)
    if (
        digest(target.data) != parent["source"]
        or target.data_offset != parent["offset"]
    ):
        raise ValueError("Wrong starting projection")
    data = target.data.reshape(p.W, -1, p.q6.SIZE)
    codes, scales = p.q6.extract(data)
    tok = AutoTokenizer.from_pretrained(
        b.infer.path_for(b.SMALL),
        padding_side="left",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    y, legal, pairs = d.curriculum(tok)
    x, rms, basis, z, top, scores, error = d.readout()
    vocab = np.array(c.config()["vocab"])
    original = top[:, 0] == vocab[y]
    reference = [
        int((legal & (vocab[None, :] == top[:, 0, None])).any(1).sum()),
        int(original.sum()),
        int(original[pairs].all(1).sum()),
        counts(z, legal, y, pairs)[1],
    ]
    groups = [skill for skill, _ in r.pairs(r.TUNE)]
    normalized = x / rms[:, None]
    ranks = f.orders(normalized, pairs, y, z.shape[1], groups)
    doc = {
        "source": parent["source"],
        "offset": parent["offset"],
        "edits": {},
        "ids": {k: v.tolist() for k, v in ranks.items()},
        "error": error,
        "original": reference,
    }
    fmt = f.common(z, legal, top, scores, vocab)
    print("Unedited legal, correct, pairs, legal-only pairs", reference, flush=True)
    for rank, ids in ranks.items():
        selected = normalized[:, ids]
        updates = f.proposals(selected, y, legal, pairs, groups, basis, z, fmt)
        for kind in TREATMENTS:
            arm = rank + "-" + kind
            delta = updates[kind]
            change, record = write_patch(
                arm, data, codes, scales, ids, x[:, ids], delta
            )
            for key, edit in (("before", delta), ("after", change)):
                record[key] = counts(z + selected @ (edit.T @ basis.T), legal, y, pairs)
            doc["edits"][arm] = record
            print(
                arm,
                round(record["norm"], 4),
                record["before"],
                record["after"],
                flush=True,
            )
    b.ref.STORE.save(DONE, cfg, doc, checked)
    return checked()


@cache
def runtime():
    unit = isolated(e)
    unit.ROOT = ROOT / "tests"
    unit.ARMS = ARMS
    unit.pack = sys.modules[__name__]
    return unit


def jobs():
    from campaign import Work

    yield Work(
        "reasoning-choice-fit", DONE, ("bash", "run-reasoning-choice"), (c.DONE,)
    )
    for arm in ARMS:
        for panel in e.test.PANELS:
            deps = [DONE, e.marker(e.BASE, panel), e.marker(p.GUIDED, panel)]
            if panel == e.test.OTHER:
                deps.append(runtime().marker(arm, e.test.INITIAL))
            yield Work(
                f"reasoning-choice-{arm}-{panel}",
                runtime().marker(arm, panel),
                ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, arm, panel),
                tuple(deps),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            fit()
        else:
            _, arm, panel = sys.argv
            print("Verified standalone contrasts", runtime().run(arm, panel)["bytes"])
