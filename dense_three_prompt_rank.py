"""Form per-layer response Grams over the entire history without storing the prompts."""

import math
from pathlib import Path

import dense_three_prompt_states as scan
from binding_portable import checksum

rank, states = scan.rank, scan.states
fit = rank.fit
SCRIPT = Path(__file__)
READY = scan.READY
ROWS = 3 + 2 * scan.COPIES


def config():
    return {
        "driver": checksum(SCRIPT),
        "baseline": checksum(rank.SCRIPT),
        "capture": scan.config(),
    }


def gram(x, d, width, step=128):
    """Accumulate dot products across position buckets before normalizing."""
    import numpy as np

    n, features = x.shape
    if (
        n < 1
        or not width
        or features % width
        or d.ndim != 2
        or d.shape[1] != features
        or step < 1
    ):
        raise ValueError("Incompatible response groups")
    count = features // width
    acc = np.zeros((count, count), dtype=float)
    for start in range(0, n, step):
        batch = x[start : start + step]
        parts = np.empty((count, len(batch), d.shape[0]), dtype=np.float32)
        for j, out in enumerate(parts):
            s = slice(j * width, (j + 1) * width)
            np.matmul(batch[:, s], d[:, s].T, out=out)
        if start == 0:
            ref = batch[:8] @ d.T
            if np.linalg.norm(parts[:, :8].sum(0) - ref) > 1e-5 * np.linalg.norm(ref):
                raise ValueError("Missing response components")
        flat = parts.reshape(count, -1)
        acc += flat @ flat.T
    if not np.isfinite(acc).all() or acc.sum() <= 0:
        raise ValueError("Empty history measurement")
    return (acc + acc.T) / (2 * acc.sum())


def earlier(gg, base, adapters, key, x, splits):
    import numpy as np

    down = base[key]
    if down.tensor_type.name != "Q3_K":
        raise ValueError("Unexpected encoding")
    d = gg.quants.dequantize(down.data.reshape(rank.W, -1), down.tensor_type).astype(
        np.float32
    )
    a, b = key + rank.screen.w.A, key + rank.screen.w.B
    if a in adapters or b in adapters:
        d += (2 / adapters[a].shape[0]) * (adapters[b] @ adapters[a])
    width = x.shape[-1]
    if d.shape != (rank.W, width) or not np.isfinite(d).all():
        raise ValueError("Changed projection")
    out = []
    for ix, _, cmd in splits:
        data = []
        for copy in range(scan.COPIES):
            for rows in (ix, cmd):
                batch = np.ascontiguousarray(x[rows, copy, :, :]).reshape(-1, width)
                data.append(gram(batch, d, rank.GROUP))
        out.append(np.stack(data))
    return out


def read_inputs(folder):
    import numpy as np

    z = scan.extractor(folder)
    p = z.checked()
    scan.same(states.checked(), p)
    raw = np.memmap(p, dtype="<f4", mode="r", shape=(states.N, scan.STRIDE // 4))
    x = raw[:, states.STRIDE // 4 :].reshape(
        states.N, scan.COPIES, scan.BUCKETS, scan.COLUMNS
    )
    return x, checksum(p)


def compute(folder):
    import numpy as np

    import bit_tensors

    x, sha = read_inputs(folder)
    gg = bit_tensors.library()
    paths = fit.parent()
    reference = fit.checked()["files"][fit.BASE]
    verify = fit.local.cut.depth.tr.r.t.a.verify
    verify(reference, paths)
    main, side = [gg.GGUFReader(str(p)) for p in paths]
    if side.fields["adapter.lora.alpha"].contents() != 2:
        raise ValueError("Changed adapter scale")
    base = {t.name: t for t in main.tensors}
    adapters = {t.name: t.data.astype(np.float32) for t in side.tensors}
    last = rank.matrices()
    splits = rank.partitions()
    phases = [[], []]
    shift = 0
    for i, n in enumerate(states.WIDTHS):
        extra = earlier(
            gg,
            base,
            adapters,
            f"blk.{i}.ffn_down.weight",
            x[:, :, :, shift : shift + n],
            splits,
        )
        for values, output, original in zip(extra, phases, last, strict=True):
            output.append(np.concatenate((original[i], values)).tolist())
        print("Combined earlier and final positions", i, n, flush=True)
        shift += n
    verify(reference, paths)
    if shift != scan.COLUMNS:
        raise ValueError("Incomplete group coverage")
    return {"raw": sha, "train": phases[0], "hold": phases[1]}


def validate(doc):
    if set(doc) != {"raw", "train", "hold"} or len(doc["raw"]) != 64:
        raise ValueError("Incomplete reading statistics")
    for phase in (doc["train"], doc["hold"]):
        for block, n in zip(phase, rank.SIZES, strict=True):
            if len(block) != ROWS:
                raise ValueError("Missing statistics")
            for m in block:
                if (
                    len(m) != n
                    or any(len(line) != n for line in m)
                    or any(m[i][i] < 0 for i in range(n))
                    or any(
                        m[i][j] != m[j][i] or not math.isfinite(m[i][j])
                        for i in range(n)
                        for j in range(n)
                    )
                    or not math.isclose(sum(map(sum, m)), 1.0, abs_tol=1e-6)
                ):
                    raise ValueError("Invalid response Gram")
    return doc


def checked(file=READY):
    return validate(fit.local.STORE.load(file, config()))


def run():
    if READY.is_file():
        return checked()
    cfg = config()
    doc = compute(Path("/reading"))
    if cfg != config():
        raise ValueError("Changed sources")
    fit.local.STORE.save(READY, cfg, doc, checked)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
