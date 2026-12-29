"""Isolate last-block tool directions by reversible single steps in the Q3_K lattice."""

import math

import rule_compose as mix
from binding_portable import checksum
from channel_transfer import write_file
from inquiry import write
from skills_probe import digest
from width_study import read

b = mix.b
ROOT = mix.ROOT / "codes"
DONE = ROOT / "fit.json"
METHODS = {"project": 1, "reflect": -1}
LIMIT = 128
STARTS = [19267, 1488, 57445, 14089]
NAMES = [82027, 7492, 29052, 6192, 2800, 3381, 69136, 120101, 21994, 41379, 48028, 7371]


def config():
    meta = read(mix.DONE)["config"]
    return {
        "version": 1,
        "parent": mix.checked()["sha256"],
        "rows": read(b.DONE)["data"]["rows"],
        "limit": LIMIT,
        "tokens": STARTS + NAMES,
        "controls": METHODS,
        "bytes": meta["bytes"],
        "parameters": meta["parameters"],
    }


def path(k):
    if k not in METHODS:
        raise ValueError("Unknown column edit")
    return ROOT / (k + ".gguf")


def job():
    import rule_compose_trial as trial
    from campaign import Work

    return Work(
        "rule-tool-codes",
        DONE,
        ("./torch-run", "rule_tool_codes.py"),
        (mix.DONE, trial.marker("repacked", "tools"), trial.marker(mix.BOTH, "logic")),
    )


def layout(blocks, idx):
    import numpy as np

    if (
        blocks.dtype != np.uint8
        or blocks.ndim != 2
        or blocks.shape[1] != 110
        or not len(idx)
        or len(idx) != len(set(idx))
        or min(idx) < 0
        or max(idx) >= 256
    ):
        raise ValueError("Invalid Q3_K block indices")
    x = np.array(idx)
    cols = x % 32
    group = x // 16
    lo = (blocks[:, 96 + group % 8] >> (4 * (group // 8))) & 15
    hi = (blocks[:, 104 + group % 4] >> (2 * (group // 4))) & 3
    scales = (lo + 16 * hi).astype(np.int16) - 32
    d = blocks[:, 108:].copy().view("<f2").astype(np.float64)
    steps = d * scales
    ql = (blocks[:, 32 + 32 * (x // 128) + cols] >> (2 * ((x // 32) % 4))) & 3
    qh = (blocks[:, cols] >> (x // 32)) & 1
    codes = (ql + 4 * qh).astype(np.int16) - 4
    if not np.isfinite(steps).all():
        raise ValueError("Nonfinite scale")
    return codes, steps


def replace(blocks, idx, codes):
    import numpy as np

    old, _ = layout(blocks, idx)
    if (
        codes.shape != old.shape
        or not np.issubdtype(codes.dtype, np.signedinteger)
        or codes.min() < -4
        or codes.max() > 3
    ):
        raise ValueError("Invalid signed codes")
    out = blocks.copy()
    for i, j in enumerate(idx):
        value = (codes[:, i] + 4).astype(np.uint8)
        col, bit = j % 32, j // 32
        place, shift = 32 + 32 * (j // 128) + col, 2 * (bit % 4)
        out[:, col] = (out[:, col] & (255 ^ (1 << bit))) | ((value >> 2) << bit)
        out[:, place] = (out[:, place] & (255 ^ (3 << shift))) | ((value & 3) << shift)
    if not np.array_equal(layout(out, idx)[0], codes):
        raise ValueError("Edited values do not round-trip")
    return out


def solve(u, codes, steps):
    """Greedy integer descent on output scores. Both directions must be legal."""
    import numpy as np

    if (
        u.ndim != 2
        or u.shape[0] != 16
        or steps.ndim != 2
        or steps.shape != codes.shape
        or u.shape[1] != len(codes)
        or not np.isfinite(u).all()
        or not np.isfinite(steps).all()
        or codes.min() < -4
        or codes.max() > 3
    ):
        raise ValueError("Invalid projection")
    updates = np.zeros(codes.shape, dtype=np.int16)
    old = u @ (steps * codes)
    for col, response in enumerate(old.T):
        diff = np.zeros(16)
        diff[:4] = -response[:4]
        a = u * steps[:, col]
        costs = (a * a).sum(0)
        allowed = (codes[:, col] > -4) & (codes[:, col] < 3) & (costs > 0)
        for _ in range(LIMIT):
            projection = np.einsum("i,ij->j", diff, a)
            gain = np.where(allowed, 2 * abs(projection) - costs, -np.inf)
            choice = gain.argmax()
            if gain[choice] <= 0:
                break
            move = 1 if projection[choice] > 0 else -1
            allowed[choice] = False
            updates[choice, col] = move
            diff -= a[:, choice] * move
    return updates


def response(u, columns, base):
    import numpy as np

    def rms(a):
        return float(np.sqrt(np.mean(a * a)))

    scores = u @ columns
    return [
        rms(scores[:4]),
        rms(scores[1] - scores[0]),
        rms(scores[4:] - base[4:]),
        float(abs(scores[4:] - base[4:]).max()),
    ]


def inputs(gg, source, cfg):
    import numpy as np
    from transformers import AutoTokenizer

    live = b.m.r.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    text = ("FACT", "WEB", "YES", "NO", *b.m.r.NAMES)
    if [tok.encode(" " + v, add_special_tokens=False)[0] for v in text] != cfg[
        "tokens"
    ]:
        raise ValueError("Unexpected decision tokens")
    fields = {t.name: t for t in source.tensors}
    emb = fields["token_embd.weight"]
    if "output.weight" in fields or int(emb.tensor_type) != 14:
        raise ValueError("Expected a tied Q6_K output")
    rows = emb.data.reshape(131072, 2520)[cfg["tokens"]]
    raw = gg.dequantize(rows, emb.tensor_type)
    u = raw.astype(np.float64) * mix.e.norm_tensor(source).data.reshape(1, 3072)
    return u


def export(gg, cfg):
    import numpy as np

    source = gg.GGUFReader(str(mix.OUTPUT))
    u = inputs(gg, source, cfg)
    tensor = b.p.values(source)[2]
    ids = cfg["rows"]
    group = ids[0] // 256
    b.p.spans(group, ids, b.WIDTH)
    idx = [i % 256 for i in ids]
    blocks = tensor.data.reshape(3072, b.N, 110)[:, group, :].copy()
    codes, steps = layout(blocks, idx)
    original = gg.dequantize(blocks, tensor.tensor_type)
    if not np.array_equal(original[:, idx], codes * steps):
        raise ValueError("Decoder disagreement")
    delta = solve(u, codes, steps)
    base = u @ original[:, idx]
    scores = {mix.BOTH: response(u, original[:, idx], base)}
    files = {}
    other = np.ones(256, dtype=bool)
    other[idx] = False
    for k, sign in METHODS.items():
        changed = codes + sign * delta
        edited = replace(blocks, idx, changed)
        if not np.array_equal(replace(edited, idx, codes), blocks):
            raise ValueError("Irreversible edit")
        chunks = {
            int(tensor.data_offset) + (i * b.N + group) * 110: edited[i].tobytes()
            for i in np.flatnonzero((edited != blocks).any(1)).tolist()
        }
        tmp = path(k).with_suffix(".verified")
        files[k] = write_file(mix.OUTPUT, tmp, chunks)
        if path(k).exists() and checksum(path(k)) != files[k]:
            raise ValueError("Previous trial produced different codes")
        tmp.replace(path(k))
        saved = gg.GGUFReader(str(path(k)))
        down = b.p.values(saved)[2]
        actual = down.data.reshape(3072, b.N, 110)[:, group, :].copy()
        decoded = gg.dequantize(actual, down.tensor_type)
        if (
            down.data_offset != tensor.data_offset
            or path(k).stat().st_size != cfg["bytes"]
            or sum(int(v.n_elements) for v in saved.tensors) != cfg["parameters"]
            or not np.array_equal(actual, edited)
            or not np.array_equal(actual[:, 96:], blocks[:, 96:])
            or not np.array_equal(decoded[:, other], original[:, other])
            or not np.array_equal(decoded[:, idx], steps * changed)
        ):
            raise ValueError("Unexpected physical change")
        scores[k] = response(u, decoded[:, idx], base)
        print(k, scores[k], flush=True)
    return {
        "files": files,
        "scores": scores,
        "steps": np.count_nonzero(delta, axis=0).tolist(),
        "norm": float(np.linalg.norm(steps * delta)),
    }


def validate(cfg, data):
    files = data["files"]
    scores = data["scores"]
    if (
        set(files) != set(METHODS)
        or len({cfg["parent"], *files.values()}) != 3
        or len(data["steps"]) != 24
        or any(type(x) != int or not 0 <= x <= LIMIT for x in data["steps"])
        or not 0 < data["norm"] < math.inf
        or set(scores) != {mix.BOTH, *METHODS}
        or any(
            len(row) != 4 or not all(0 <= v < math.inf for v in row)
            for row in scores.values()
        )
        or scores[mix.BOTH][2:] != [0, 0]
        or any(
            len(sha) != 64 or path(k).stat().st_size != cfg["bytes"]
            for k, sha in files.items()
        )
    ):
        raise ValueError("Invalid packed study")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed column study")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run():
    import bit_tensors

    cfg = config()
    if checksum(mix.OUTPUT) != cfg["parent"]:
        raise ValueError("Different parent")
    ROOT.mkdir(parents=True, exist_ok=True)
    data = export(bit_tensors.library(), cfg)
    if cfg != config() or checksum(mix.OUTPUT) != cfg["parent"]:
        raise ValueError("Changed deployment")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified", sum(data["steps"]), data["scores"])


if __name__ == "__main__":
    run()
