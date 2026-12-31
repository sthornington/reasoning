"""Mount a signed product in two existing layer-23 channels via small LoRA deltas."""

import math
from pathlib import Path

import dense_switch_product as p
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, r, s, c, j = p.f, p.r, p.s, p.c, p.j
ROOT = s.ROOT / "pair"
SCRIPT = Path(__file__)
READY = ROOT / "export.json"
ALPHA = 2.0
LAYER = 23
HIDDEN = 8448
WIDTH = c.base.DIMS[c.W]
PREFIX = f"blk.{LAYER}.ffn_"
GATE, UP, DOWN, NORM = (PREFIX + x + ".weight" for x in ("gate", "up", "down", "norm"))
A, B = ".lora_a", ".lora_b"
MODES = {"padded": None, "muted": 0, "positive": 1, "negative": -1}
EXTRA = 8 * (WIDTH + HIDDEN)


def config():
    return {
        "script": checksum(SCRIPT),
        "reader": read(p.READY)["digest"],
        "source": r.deployment(c.BASE)[1],
        "layer": LAYER,
        "alpha": ALPHA,
    }


def adapter(m):
    if m not in MODES:
        raise ValueError("Unknown pair edit")
    return ROOT / (m + ".gguf")


def design(heads, gain, rms, magnitude):
    import numpy as np

    h = heads * gain
    return h.T @ np.linalg.solve(
        h @ h.T, np.array([1.0, -1.0, 1.0, -1.0]) * 1.5 * rms / magnitude
    )


def restrict(old, pair, gate, up, down, g, u, value, sign):
    import numpy as np

    if len(set(pair)) != 2 or sign not in MODES.values():
        raise ValueError("Expected two channels")
    a, b = old[DOWN + A], old[DOWN + B]
    if len(a) != 4 or b.shape[1] != 4:
        raise ValueError("Wrong starting rank")
    new = dict(old)
    for name, delta in ((GATE, np.stack([g, -g]) - gate), (UP, np.stack([u, u]) - up)):
        if name + A in old or name + B in old:
            raise ValueError("Gate or up already adapted")
        left = delta.astype("<f2")
        right = np.zeros((a.shape[1], 2), dtype="<f2")
        if sign is not None:
            right[pair, :] = np.eye(2)
        new[name + A], new[name + B] = left, right
    left = np.pad(a, ((0, 4), (0, 0)))
    right = np.pad(2 * b, ((0, 0), (0, 4)))
    if not np.array_equal(right[:, :4].astype(float) / 2, b):
        raise ValueError("Rank change alters prior adapter")
    if sign is not None:
        left[4:6, pair] = np.eye(2)
        right[:, 4:6] = (np.stack([value, -value], axis=1) * sign - down) * 4
    new[DOWN + A], new[DOWN + B] = left, right
    if any(not np.isfinite(x).all() or x.dtype != "<f2" for x in new.values()):
        raise ValueError("Invalid adapter")
    return new


def write(gg, dest, mats):
    tmp = dest.with_suffix(".pending")
    w = gg.GGUFWriter(str(tmp), "mistral3")
    w.add_type(gg.GGUFType.ADAPTER)
    w.add_string(gg.Keys.Adapter.TYPE, "lora")
    w.add_float32(gg.Keys.Adapter.LORA_ALPHA, ALPHA)
    for name, x in mats.items():
        w.add_tensor(name, x)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    fresh = gg.GGUFReader(str(tmp))
    saved = {x.name: x.data for x in fresh.tensors}
    if (
        float(fresh.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != ALPHA
        or saved.keys() != mats.keys()
        or any(
            saved[n].shape != v.shape or saved[n].tobytes() != v.tobytes()
            for n, v in mats.items()
        )
    ):
        raise ValueError("Serialized adapter changed")
    tmp.replace(dest)


def checked(file=READY, verify=False):
    cfg = config()
    doc = j.c.load(file, cfg)
    src = cfg["source"]
    if len(set(doc["pair"])) != 2 or not all(0 <= i < HIDDEN for i in doc["pair"]):
        raise ValueError("Missing pair")
    refs = doc["refs"]
    if set(refs) != set(MODES) or len({v["adapter"] for v in refs.values()}) != len(
        MODES
    ):
        raise ValueError("Incomplete arms")
    for m, ref in refs.items():
        if (
            ref["parameters"] != src["parameters"] + EXTRA
            or ref["model"] != src["model"]
            or ref["bytes"]
            != r.model(c.BASE).stat().st_size + adapter(m).stat().st_size
            or (verify and checksum(adapter(m)) != ref["adapter"])
        ):
            raise ValueError("Different physical files")
    if any(not math.isfinite(a) or a < 0 for a in doc["diagnostics"]):
        raise ValueError("Nonfinite diagnostic")
    return doc


def deployment(m):
    if m in (c.BASE, c.RESET):
        return r.deployment(c.BASE)
    return c.W, checked()["refs"][m], (r.model(c.BASE), adapter(m))


def compute(gg, base, original):
    import numpy as np

    teacher = p.checked()
    if teacher["pick"]["product"] != LAYER:
        raise ValueError("Unexpected selected layer")
    train = s.study()[s.TRAIN]
    y = p.labels(train, f.teacher.checked(s.TRAIN)["rows"])
    path = r.marker(c.BASE).with_suffix(".bin")
    x = next(z for k, z in p.vectors(path) if k == LAYER)[: r.N]
    w = x.T @ p.fit(x @ x.T, np.arange(r.N), y)
    if digest(w.tolist()) != teacher["results"][str(LAYER)]["hash"]:
        raise ValueError("Rebuilt factors differ")
    old = gg.GGUFReader(str(original))
    if float(old.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != ALPHA:
        raise ValueError("Changed adapter scale")
    mats = {t.name: t.data for t in old.tensors}
    tab = {t.name: t for t in gg.GGUFReader(str(base)).tensors}

    def unpack(name, n):
        z = tab[name]
        if z.tensor_type != gg.GGMLQuantizationType.Q3_K:
            raise ValueError("Changed quantization")
        return gg.dequantize(z.data.reshape(n, -1), z.tensor_type).astype("f")

    norm = tab[NORM].data.ravel().astype(float)
    g, u = (w[:, 1:3] / (np.sqrt(WIDTH) * norm[:, None])).T
    inputs = x * (np.sqrt(WIDTH) * norm)
    gate, up = unpack(GATE, HIDDEN), unpack(UP, HIDDEN)
    down = unpack(DOWN, WIDTH)
    down += 0.5 * mats[DOWN + B].astype("f") @ mats[DOWN + A].astype("f")

    def activate(a, b):
        return a / (1 + np.exp(-np.clip(a, -100, 100))) * b

    z = activate(inputs @ gate.T, inputs @ up.T)
    risk = (z * z).mean(axis=0) * np.sum(down * down, axis=0, dtype=float)
    pair = np.argsort(risk, kind="stable")[:2].tolist()
    if not np.isfinite(risk).all():
        raise ValueError("Nonfinite channel score")
    gate, up, down = (
        gate[pair].astype(float),
        up[pair].astype(float),
        down[:, pair].astype(float),
    )
    data = np.memmap(
        path,
        dtype="<f4",
        mode="r",
        shape=(r.TOTAL + len(r.REPEATS), c.trace.stride(c.W) // 4),
    )
    rms = float(
        np.median(
            np.sqrt(
                np.mean(data[: r.N, 51 * WIDTH : 52 * WIDTH].astype(float) ** 2, axis=1)
            )
        )
    )
    product = (x @ w[:, 1]) * (x @ w[:, 2])
    magnitude = float(np.median(np.abs(product)))
    emb = f.g.tab.matrix(gg, base, WIDTH)
    heads = gg.dequantize(
        emb.data.reshape(f.g.tab.VOCAB, -1)[list(f.TOKENS)], emb.tensor_type
    ).astype(float)
    value = design(heads, tab["output_norm.weight"].data.ravel(), rms, magnitude)
    refs = {}
    src = r.deployment(c.BASE)[1]
    errors = []
    for m, sign in MODES.items():
        new = restrict(mats, pair, gate, up, down, g, u, value, sign)
        if (
            sum(v.size for v in new.values()) - sum(v.size for v in mats.values())
            != EXTRA
        ):
            raise ValueError("Wrong parameter count")
        if sign is not None:

            def adjusted(name, prior, new=new):
                return prior + new[name + B][pair, :].astype(float) @ new[
                    name + A
                ].astype(float)

            actual = activate(
                inputs @ adjusted(GATE, gate).T, inputs @ adjusted(UP, up).T
            )
            out = down + new[DOWN + B][:, 4:6].astype(float) / 4
            expected = sign * product[:, None] * value
            denom = np.linalg.norm(product) * np.linalg.norm(value)
            errors.append(float(np.linalg.norm(actual @ out.T - expected) / denom))
        dest = adapter(m)
        write(gg, dest, new)
        refs[m] = {
            **src,
            "parameters": src["parameters"] + EXTRA,
            "bytes": base.stat().st_size + dest.stat().st_size,
            "adapter": checksum(dest),
        }
    stats = [
        float(risk[pair].sum() / risk.sum()),
        rms,
        magnitude,
        float(np.linalg.norm(value)),
        *errors,
    ]
    return {"pair": pair, "refs": refs, "diagnostics": stats}


def run():
    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    r.checked(c.BASE, verify=True)
    _, ref, paths = r.deployment(c.BASE)
    r.t.a.verify(ref, paths)
    doc = compute(bit_tensors.library(), *paths)
    r.t.a.verify(ref, paths)
    j.c.save(READY, cfg, doc, lambda f: checked(f, True))
    print("Verified two-channel exports", doc["pair"], doc["diagnostics"], flush=True)


def job():
    from campaign import Work

    return Work(
        "forms-pair-export",
        READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--forms-pair"),
        (p.READY, r.marker(c.BASE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
