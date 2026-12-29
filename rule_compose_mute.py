"""Separate losing 24 old channels from repacking and using their replacements."""

import shutil

import rule_compose as mix
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

b = mix.b
ROOT = mix.ROOT / "mute"
DONE = ROOT / "files.json"
PARENTS = {"removed": mix.TOOL, "repacked": mix.BOTH}
FIELDS = tuple(PARENTS)


def job():
    from campaign import Work

    return Work(
        "rule-compose-mute",
        DONE,
        ("./torch-run", "rule_compose_mute.py"),
        (mix.DONE, b.DONE),
    )


def path(k):
    if k not in PARENTS:
        raise ValueError("Unknown ablation")
    return ROOT / (k + ".gguf")


def config():
    combined = mix.checked()
    cfg = read(mix.DONE)["config"]
    fit = read(b.DONE)["data"]
    return {
        "version": 1,
        "rows": fit["rows"],
        "bytes": cfg["bytes"],
        "parameters": cfg["parameters"],
        "zero": fit["files"]["silent"]["sha256"],
        "parents": {mix.TOOL: cfg["sources"][mix.TOOL], mix.BOTH: combined["sha256"]},
    }


def checked():
    doc = read(DONE)
    cfg = config()
    hashes = doc["data"]
    if (
        cfg != doc["config"]
        or digest(hashes) != doc["digest"]
        or set(hashes) != set(PARENTS)
        or len({*hashes.values(), *cfg["parents"].values()}) != 4
        or any(
            len(v) != 64 or path(k).stat().st_size != cfg["bytes"]
            for k, v in hashes.items()
        )
    ):
        raise ValueError("Changed ablation")
    return hashes


def verify_source(cfg):
    if checksum(b.path("silent")) != cfg["zero"] or any(
        checksum(mix.PATHS[k]) != sha for k, sha in cfg["parents"].items()
    ):
        raise ValueError("Unexpected original weights")


def export(k, gg, cfg, zero):
    import numpy as np

    src = mix.PATHS[PARENTS[k]]
    book = gg.GGUFReader(str(src))
    up = b.p.values(book)[1]
    stride = 3072 // 256 * 144
    ids = cfg["rows"]
    b.p.spans(ids[0] // b.p.BLOCK, ids, b.WIDTH)
    if up.data.nbytes != stride * b.WIDTH or zero.shape != (len(ids), stride):
        raise ValueError("Wrong Q4 row layout")
    tmp = path(k).with_suffix(".partial")
    shutil.copyfile(src, tmp)
    with tmp.open("r+b") as fp:
        for i, row in zip(ids, zero, strict=True):
            fp.seek(up.data_offset + stride * i)
            if fp.write(row.tobytes()) != stride:
                raise ValueError("Incomplete row")
    saved = gg.GGUFReader(str(tmp))
    proj = b.p.values(saved)[1]
    b.m.edit.inv.verify_bytes(book.data, saved.data, up.data_offset, stride, ids)
    if (
        proj.data_offset != up.data_offset
        or not np.array_equal(proj.data.reshape(b.WIDTH, stride)[ids], zero)
        or tmp.stat().st_size != cfg["bytes"]
        or sum(int(v.n_elements) for v in saved.tensors) != cfg["parameters"]
    ):
        raise ValueError("Wrong exported file")
    sha = checksum(tmp)
    if path(k).exists() and checksum(path(k)) != sha:
        raise ValueError("Changed ablation result")
    tmp.replace(path(k))
    return sha


def run():
    import numpy as np

    import bit_tensors

    gg = bit_tensors.library()
    cfg = config()
    verify_source(cfg)
    ROOT.mkdir(parents=True, exist_ok=True)
    silent = gg.GGUFReader(str(b.path("silent")))
    up = b.p.values(silent)[1]
    zero = up.data.reshape(b.WIDTH, -1)[cfg["rows"]].copy()
    if np.count_nonzero(gg.dequantize(zero, up.tensor_type)):
        raise ValueError("Nonzero silent row")
    hashes = {k: export(k, gg, cfg, zero) for k in PARENTS}
    verify_source(cfg)
    write(DONE, {"config": cfg, "data": hashes, "digest": digest(hashes)})
    checked()
    print("Checked 24 exact zeros in each file")


if __name__ == "__main__":
    run()
