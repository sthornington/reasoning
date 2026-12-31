"""Locate high-output constant channels for follow-up causal comparisons."""

import math
from pathlib import Path

import dense_budget_gram as g
from binding_portable import checksum
from width_study import read

tr, m, c, p = g.tr, g.m, g.c, g.p
DONE = tr.ROOT / "start_scan.json"


def config():
    return {
        "driver": checksum(Path(__file__)),
        "native": read(tr.DONE)["digest"],
        "weights": tr.s.files(tr.s.WIDE)[1],
        "positions": checksum(Path(tr.a.__file__)),
        "columns": checksum(Path(m.__file__)),
    }


def shares(x, norm):
    import numpy as np

    energy = np.square(x, dtype=float).sum(axis=0)
    weighted = energy * norm
    if not np.isfinite(weighted).all() or np.any(norm < 0) or not weighted.sum() > 0:
        raise ValueError("Invalid contributions")
    return weighted / weighted.sum(), energy / energy.sum()


def measure(start, later, norm, split=512):
    import numpy as np

    if (
        not 0 < split < len(start)
        or start.shape[1:] != norm.shape
        or later.shape[1:] != norm.shape
    ):
        raise ValueError("Mismatched shapes")
    before, raw = shares(start[:split], norm)
    after, check = shares(start[split:], norm)
    other, _ = shares(later, norm)
    col = int(before.argmax())
    return {
        "index": col,
        "train": float(before[col]),
        "check": float(after[col]),
        "later": float(other[col]),
        "winner": int(after.argmax()),
        "raw": int(raw.argmax()),
        "ties": int(np.count_nonzero(raw == raw.max())),
        "examples": [
            [i, float(check[i]), float(after[i]), float(other[i])]
            for i in (0, 2, 8352)
            if i < len(norm)
        ],
    }


def checked(file=None):
    doc = c.load(file or DONE, config())
    if len(doc) != 25:
        raise ValueError("Missing layers")
    for rec in doc:
        if not (
            0 < rec["ties"] <= m.FULL
            and all(0 <= rec[k] < m.FULL for k in ("index", "winner", "raw"))
        ):
            raise ValueError("Invalid channel")
        if [i for i, *_ in rec["examples"]] != [0, 2, 8352]:
            raise ValueError("Missing controls")
        values = [rec[k] for k in ("train", "check", "later")]
        values.extend(x for _, *v in rec["examples"] for x in v)
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in values):
            raise ValueError("Invalid fractions")
    return doc


def run():
    import numpy as np

    import bit_tensors

    if DONE.exists():
        return checked()
    cfg = config()
    trace = tr.checked()
    ids = tr.a.c.d.inputs()
    if (
        len(ids) != 768
        or any(q[0] != 1 for q in ids)
        or any(row[0] != 0 for row in tr.a.positions(list(map(len, ids))))
    ):
        raise ValueError("Unexpected starting position")
    base, adapter = tr.s.verify(tr.s.WIDE)
    gg = bit_tensors.library()
    layers = {x.name: x for x in gg.GGUFReader(str(base)).tensors}
    reader = gg.GGUFReader(str(adapter))
    mats = {x.name: x.data for x in reader.tensors}
    if reader.fields[gg.Keys.Adapter.LORA_ALPHA].contents() != 8 or len(
        mats
    ) != 2 * len(p.ADAPTED):
        raise ValueError("Unexpected adapter")
    store = np.memmap(trace, dtype="<f4", mode="r", shape=(768, 151, m.FULL))
    early = store[:, :125].reshape(768, 25, 5, m.FULL)
    out = []
    for i in range(25):
        w = layers[f"blk.{i}.ffn_down.weight"]
        if w.tensor_type.name != "Q3_K":
            raise ValueError("Unexpected precision")
        down = (
            gg.dequantize(w.data, w.tensor_type).reshape(m.HIDDEN, m.FULL).astype("f")
        )
        if i in p.ADAPTED:
            left, right = m.names(i)
            down += 2 * (mats[right].astype("f") @ mats[left].astype("f"))
        norm = np.einsum("ij,ij->j", down, down, dtype=float)
        first = early[:, i, 0]
        later = np.concatenate(
            [early[512:, i, 1:].reshape(-1, m.FULL), store[512:, 125 + i]]
        )
        if i == 2 and not np.array_equal(first[:, 0], first[:, 8352]):
            raise ValueError("Mismatched twin")
        out.append(measure(first, later, norm))
        print("Verified layer", i, flush=True)
    c.save(DONE, cfg, out, checked)


def job():
    from campaign import Work

    return Work(
        "start-scan",
        DONE,
        ("flock", ".local/start-scan.lock", "./run-block-cut", "--start-scan"),
        (tr.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
