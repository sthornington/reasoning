"""Exact joint output-loss quadratics for dropping intact quantization groups."""

from pathlib import Path

import dense_budget_trace as tr
import dense_recover_math as m
from binding_portable import checksum
from width_study import read

c, p = tr.c, tr.pack
ROOT = tr.ROOT / "gram"
DONE = ROOT / "complete.json"
N = 26


def cfg():
    return {
        "driver": checksum(Path(__file__)),
        "tracer": checksum(Path(tr.__file__)),
        "trace": read(tr.DONE)["digest"],
        "views": checksum(Path(m.e.__file__)),
        "source": tr.s.files(tr.s.WIDE)[1],
        "group": m.BLOCK,
    }


def normalized(samples):
    import numpy as np

    x = samples.reshape(len(samples), -1)
    g = (x @ x.T).astype(float)
    g = (g + g.T) / 2
    if not np.isfinite(g).all() or g.sum() <= 0:
        raise ValueError("No output")
    return g / g.sum()


def matrices(down, last, early, test):
    import numpy as np

    start, n = (512, 256) if test else (0, 512)
    count = n // 4

    def out(x):
        z = x.reshape(len(x), m.GROUPS, m.BLOCK).transpose(1, 0, 2)
        return z @ down

    # Apply the original paired view transformation to the group outputs.
    y = out(last[start : start + n])
    power = [normalized(y[:, i : i + count]) for i in range(0, n, count)]
    for j in range(3):
        part = y[:, j * count : (j + 1) * count]
        power.append(normalized(part[:, ::2] - part[:, 1::2]))
    blocks = y[:, -count:].reshape(m.GROUPS, -1, 8, m.HIDDEN)
    power.append(normalized(blocks[:, :, [0, 0, 3, 7]] - blocks[:, :, [2, 4, 6, 5]]))
    # Independently replay a nontrivial set of deletions through the reference views.
    mask = list(range(1, m.GROUPS, 4))
    observed = [g[mask][:, mask].sum() for g in power]
    actual = m.e.views(y.sum(axis=0))
    diff = m.e.views(y[mask].sum(axis=0))
    values = [
        float(np.square(a).sum(dtype=float) / np.square(b).sum(dtype=float))
        for a, b in zip(diff, actual, strict=True)
    ]
    if not np.allclose(observed, values, rtol=1e-4, atol=1e-6):
        raise ValueError("Wrong counterfactual grouping")
    del y, blocks, part, actual, diff
    if early is not None:
        g = np.zeros((m.GROUPS, m.GROUPS))
        for j in range(start, start + n, 32):
            a = out(early[j : j + 32].reshape(-1, m.FULL)).reshape(m.GROUPS, -1)
            g += a @ a.T
        power.append((g + g.T) / (2 * g.sum()))
    return np.stack(power)


def layer_path(i):
    return ROOT / f"{i:02d}.bin"


def matrix(i, path=None):
    import numpy as np

    path = path or layer_path(i)
    x = np.fromfile(path, dtype="<f8").reshape(2, 8 + int(i < 25), m.GROUPS, m.GROUPS)
    if (
        not np.isfinite(x).all()
        or not np.allclose(x, x.swapaxes(-1, -2))
        or not np.allclose(x.sum(axis=(-2, -1)), 1.0)
        or np.linalg.eigvalsh(x).min() < -1e-6
    ):
        raise ValueError("Bad deletion quadratic")
    return x


def checked(file=None):
    data = c.load(file or DONE, cfg())
    if data["grams"] != [checksum(layer_path(i)) for i in range(N)]:
        raise ValueError("Changed layer profile")
    return data


def run():
    import numpy as np

    import bit_tensors

    if DONE.is_file():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    config = cfg()
    trace = tr.checked()
    files = tr.s.verify(tr.s.WIDE)
    gg = bit_tensors.library()
    base, adapter = (gg.GGUFReader(str(v)) for v in files)
    tables = {x.name: x for x in base.tensors}
    mats = {x.name: x.data for x in adapter.tensors}
    if adapter.fields[gg.Keys.Adapter.LORA_ALPHA].contents() != 8 or len(
        mats
    ) != 2 * len(p.ADAPTED):
        raise ValueError("Unsuitable adapter")
    store = np.memmap(
        trace, dtype="<f4", mode="r", shape=(768, tr.STRIDE // (4 * m.FULL), m.FULL)
    )
    first = store[:, :-N].reshape(768, N - 1, 5, m.FULL)
    for i in range(N):
        dst = layer_path(i)
        marker = dst.with_suffix(".json")
        spec = {**config, "layer": i}
        if marker.exists():
            if c.load(marker, spec)["sha"] != checksum(dst):
                raise ValueError("Changed intermediate")
            matrix(i)
            continue
        w = tables[f"blk.{i}.ffn_down.weight"]
        if w.tensor_type.name != "Q3_K":
            raise ValueError("Wrong format")
        down = (
            gg.dequantize(w.data, w.tensor_type).reshape(m.HIDDEN, m.FULL).astype("f")
        )
        if i in p.ADAPTED:
            left, right = m.names(i)
            down += 2 * (mats[right].astype("f") @ mats[left].astype("f"))
        weights = np.ascontiguousarray(
            down.reshape(m.HIDDEN, m.GROUPS, m.BLOCK).transpose(1, 2, 0)
        )
        values = np.stack(
            [
                matrices(
                    weights, store[:, i - N], first[:, i] if i < N - 1 else None, test
                )
                for test in (False, True)
            ]
        )
        tmp = dst.with_suffix(".partial")
        values.astype("<f8").tofile(tmp)
        matrix(i, tmp)
        tmp.replace(dst)
        c.save(
            marker, spec, {"sha": checksum(dst)}, lambda f, spec=spec: c.load(f, spec)
        )
        print("Verified layer", i, values.shape, flush=True)
    if files != tr.s.verify(tr.s.WIDE):
        raise ValueError("Parent changed")
    c.save(
        DONE, config, {"grams": [checksum(layer_path(i)) for i in range(N)]}, checked
    )


def job():
    from campaign import Work

    return Work(
        "budget-gram",
        DONE,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--budget-gram"),
        (tr.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
