"""Compact the seven active directions of Joint without rounding tiny FP16 weights."""

from pathlib import Path

import dense_joint_bridge as j
from binding_portable import checksum
from width_study import read

ROOT = j.ROOT / "compact"
SCRIPT = Path(__file__)
DONE = ROOT / "export.json"
WIDTHS = j.WIDTHS
PACK, RESTORE = "eight", "restore"
ALPHA = 2.0
LEFT = "blk.25.ffn_down.weight.lora_a"
RIGHT = "blk.25.ffn_down.weight.lora_b"


def key(w, m):
    if w not in WIDTHS or m not in (PACK, RESTORE):
        raise ValueError("Unknown compact adapter")
    return w + "-" + m


def files(w, m):
    name = key(w, m)
    base, adapter = j.files(w, j.JOINT)
    return base, adapter if m == RESTORE else ROOT / (name + ".gguf")


def pack(weights):
    import numpy as np

    if LEFT not in weights or RIGHT not in weights or len(weights) != 32:
        raise ValueError("Missing final block")
    saved = {}
    for name, x in weights.items():
        if x.dtype != "<f2" or not np.isfinite(x).all() or x.ndim != 2:
            raise ValueError("Expected finite fp16 factors")
        if name in (LEFT, RIGHT):
            y = x if name == LEFT else x.T
            if y.shape[0] != 32 or y[7:].any() or not y[:7].any(axis=1).all():
                raise ValueError("Active directions differ")
            saved[name] = (x[:8] if name == LEFT else x[:, :8]).copy()
        elif name.endswith(".lora_b") and x.shape[1] == 4:
            y = (x.astype(float) * 4).astype("<f2")
            if not np.array_equal(y.astype(float) / 4, x):
                raise ValueError("Inexact scaling")
            saved[name] = y
        elif name.endswith(".lora_a") and x.shape[0] == 4:
            saved[name] = x.copy()
        else:
            raise ValueError("Unexpected adapter site")
    return saved


def verify(weights, saved, alpha):
    import numpy as np

    if weights.keys() != saved.keys() or alpha != ALPHA:
        raise ValueError("Mismatched scaling")
    # The runtime applies alpha / rank. Check factor equality after
    # including that multiplier, then zero-extend the reduced matrices.
    for name, x in weights.items():
        y = saved[name]
        if y.dtype != x.dtype:
            raise ValueError("Changed precision")
        if name == LEFT:
            y = np.pad(y, ((0, 24), (0, 0)))
        if name == RIGHT:
            y = np.pad(y, ((0, 0), (0, 24)))
        if name.endswith(".lora_b"):
            x = x.astype(float) * 8 / x.shape[1]
            y = y.astype(float) * alpha / saved[name].shape[1]
        if not np.array_equal(x, y):
            raise ValueError("Different effective factors")


def export(gg, path, original):
    data = pack(original)
    tmp = path.with_suffix(".pending")
    writer = gg.GGUFWriter(str(tmp), "mistral3")
    writer.add_type(gg.GGUFType.ADAPTER)
    writer.add_string(gg.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gg.Keys.Adapter.LORA_ALPHA, ALPHA)
    for name, x in data.items():
        writer.add_tensor(name, x)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    rd = gg.GGUFReader(str(tmp))
    saved = {x.name: x.data for x in rd.tensors}
    if not j.identical(data, saved):
        raise ValueError("Export failed to round trip")
    verify(original, saved, float(rd.fields[gg.Keys.Adapter.LORA_ALPHA].contents()))
    tmp.replace(path)


def config():
    return {"driver": checksum(SCRIPT), "joint": read(j.DONE)["digest"], "alpha": ALPHA}


def checked(file=DONE, verify_hash=False):
    sources = j.checked(verify=verify_hash)
    results = j.c.load(file, config())
    if set(results) != {key(w, m) for w in WIDTHS for m in (PACK, RESTORE)}:
        raise ValueError("Missing comparison")
    for w in WIDTHS:
        src = sources[j.key(w, j.JOINT)]
        saved = results[key(w, PACK)]
        delta = 24 * (8448 + j.spec(w, j.JOINT)[1])
        base, adapter = files(w, PACK)
        if (
            src != results[key(w, RESTORE)]
            or saved["model"] != src["model"]
            or saved["parameters"] != src["parameters"] - delta
            or saved["bytes"] != src["bytes"] - delta * 2
            or saved["bytes"] != base.stat().st_size + adapter.stat().st_size
            or saved["adapter"] == src["adapter"]
            or verify_hash
            and saved["adapter"] != checksum(adapter)
        ):
            raise ValueError("Changed compact deployment")
    return results


def run():
    import bit_tensors

    if DONE.exists():
        return checked(verify_hash=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    sources = j.checked(verify=True)
    gg = bit_tensors.library()
    records = {}
    for w in WIDTHS:
        src = sources[j.key(w, j.JOINT)]
        path = files(w, PACK)[1]
        original = j.load(gg, files(w, RESTORE)[1])
        export(gg, path, original)
        delta = 24 * (8448 + j.spec(w, j.JOINT)[1])
        records[key(w, RESTORE)] = src
        records[key(w, PACK)] = {
            **src,
            "adapter": checksum(path),
            "parameters": src["parameters"] - delta,
            "bytes": src["bytes"] - 2 * delta,
        }
    j.c.save(DONE, cfg, records, lambda t: checked(t, True))
    print(
        "Verified both compact adapters",
        [(w, records[key(w, PACK)]["bytes"]) for w in WIDTHS],
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "joint-compact-export",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--joint-compact"),
        (j.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
