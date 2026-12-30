"""Extract the exact four added directions without the 16 original projections."""

from pathlib import Path

import dense_shared as s
from binding_portable import checksum
from width_study import read

f, c = s.f, s.c
ROOT = s.ROOT / "isolated"
DONE = ROOT / "verified.json"


def path(k):
    if k not in f.LAYOUTS:
        raise ValueError("Unknown layout")
    return ROOT / (k + ".gguf")


def config():
    return {
        "source": read(s.DONE)["digest"],
        "program": checksum(Path(__file__)),
        "site": s.d.SITE,
    }


def extract(prior, mixed):
    import numpy as np

    l, b = f.f.names(s.d.SITE)
    if set(prior) != set(mixed) or any(
        not np.array_equal(v, mixed[key])
        for key, v in prior.items()
        if key not in (l, b)
    ):
        raise ValueError("Additional changed layers")
    if not np.array_equal(mixed[l][:4], prior[l]) or not np.array_equal(
        mixed[b][:, :4], prior[b] * 2
    ):
        raise ValueError("Changed original coordinates")
    out = {l: mixed[l][4:].copy(), b: mixed[b][:, 4:].copy()}
    if any(
        x.shape != prior[k].shape
        or x.dtype != np.float16
        or not np.isfinite(x).all()
        or not x.any()
        for k, x in out.items()
    ):
        raise ValueError("Invalid isolated factors")
    return out


def export(gg, dest, mat):
    temp = dest.with_suffix(".partial")
    writer = gg.GGUFWriter(str(temp), "mistral3")
    writer.add_type(gg.GGUFType.ADAPTER)
    writer.add_string(gg.Keys.Adapter.TYPE, "lora")
    # Same effective scaling as the expanded layer, 8/8 = 4/4.
    writer.add_float32(gg.Keys.Adapter.LORA_ALPHA, 4.0)
    for key, val in mat.items():
        writer.add_tensor(key, val)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reader = gg.GGUFReader(str(temp))
    bank = {x.name: x.data for x in reader.tensors}
    if (
        float(reader.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 4
        or bank.keys() != mat.keys()
        or any(
            bank[k].shape != v.shape or bank[k].tobytes() != v.tobytes()
            for k, v in mat.items()
        )
    ):
        raise ValueError("Changed isolated update")
    temp.replace(dest)


def records(file=DONE):
    data = c.load(file, config())
    if set(data["files"]) != set(f.LAYOUTS) or len(set(data["files"].values())) != len(
        f.LAYOUTS
    ):
        raise ValueError("Missing export")
    for k, sha in data["files"].items():
        if (
            checksum(path(k)) != sha
            or not 2 * s.EXTRA
            < path(k).stat().st_size
            == data["bytes"]
            < 2 * s.EXTRA + 4096
        ):
            raise ValueError("Invalid export")
    return data


def build():
    from dense_count_fit import load

    if DONE.exists():
        return records()
    ROOT.mkdir(parents=True, exist_ok=True)
    gg = s.q.m.base.tensors.library()
    s.records()
    files = {}
    for k in f.LAYOUTS:
        prior = f.path(k, f.LIVE)
        if checksum(prior) != f.records()["files"][f.key(k, f.LIVE)]:
            raise ValueError("Original recalibration changed")
        mat = extract(load(gg, prior), load(gg, s.adapter(k, s.SHARED)))
        if sum(x.size for x in mat.values()) != s.EXTRA:
            raise ValueError("Parameter count changed")
        export(gg, path(k), mat)
        files[k] = checksum(path(k))
    c.save(DONE, config(), {"files": files, "bytes": path(k).stat().st_size}, records)
    print("Verified two rank-four corrections", path(k).stat().st_size, flush=True)


def job():
    from campaign import Work

    return Work(
        "isolated-export", DONE, ("./torch-run", "dense_isolated_rows.py"), (s.DONE,)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
