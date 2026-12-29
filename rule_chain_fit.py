"""Fold clean or sequential residual corrections into already reduced Q3_K files."""

import math
import os
import shutil
import sys

import rule_chain_states as t
from binding_portable import checksum
from channel_transfer import write_file
from inquiry import write
from skills_probe import digest
from width_study import read

p = t.p
fit = t.fit
base = fit.base
ROOT = t.ROOT
ARMS = {mode + str(n): n for n in p.DEPTHS for mode in ("local", "chain")}


def marker(n):
    if n not in p.DEPTHS:
        raise ValueError("Wrong depth")
    return ROOT / f"repair-{n}.json"


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected repair")
    return ROOT / (arm + ".gguf")


def job(n):
    from campaign import Work

    return Work(
        f"rule-chain-{n}",
        marker(n),
        ("./torch-run", "rule_chain_fit.py", str(n)),
        (t.DONE, p.DONE),
    )


def sites(layout):
    t.j.mask(layout)
    if sorted(layout) != list(layout) or 14 in layout:
        raise ValueError("Unexpected protected layout")
    return [
        (a - 1, b, a - 1 - sum(v < a for v in layout)) for a, b in t.j.f.windows(layout)
    ]


def config(n):
    key = "low" + str(n)
    marker(n)
    layout = p.scores()["choices"][key]["layout"]
    src = read(p.DONE)["files"][key]
    return {
        "version": 1,
        "trace": digest(read(t.DONE)),
        "source": src,
        "ridge": base.RIDGE,
        "layout": layout,
        "sites": [list(v) for v in sites(layout)],
        "library": checksum(base.packer.o.LIB),
    }


def arrays(data, counts, site=None):
    import numpy as np

    if site is not None and not 5 <= site <= 24:
        raise ValueError("Wrong layer")
    count = 1 if site is None else 20
    index = 0 if site is None else site - 5
    xs, ys = [], []
    cursor = 0
    for n in counts:
        begin = cursor + index * n * t.STRIDE
        end = begin + n * fit.WIDTH
        xs.append(data[begin:end].reshape(n, fit.WIDTH))
        ys.append(data[end : end + n * 3072].reshape(n, 3072))
        cursor += count * n * t.STRIDE
    if cursor != len(data):
        raise ValueError("Bad capture length")
    return np.vstack(xs), np.vstack(ys)


def correction(gg, w, x, delta):
    import numpy as np

    if int(w.tensor_type) != base.packer.Q3 or w.n_elements != fit.WIDTH * 3072:
        raise ValueError("Unexpected projection")

    def decode(data):
        return gg.dequantize(data.reshape(3072, -1), w.tensor_type)

    raw = decode(w.data)
    update = base.regress(x, delta)
    codes = base.packer.pack(np.ascontiguousarray(raw + update))
    remaining = delta - x @ (decode(codes) - raw).T
    error = float(np.linalg.norm(remaining) / np.linalg.norm(delta))
    if not 0 <= error < math.inf or codes.nbytes != w.n_bytes:
        raise ValueError("Bad ridge result")
    return codes.tobytes(), error


def repair(n, cfg, rows):
    import numpy as np

    parent = p.path("low" + str(n))
    if checksum(parent) != cfg["source"]["sha256"]:
        raise ValueError("Changed reduced parent")
    gg = base.bit_tensors.library()
    q = gg.GGUFReader(str(parent))
    weights = {w.name: w for w in q.tensors}
    intact = np.memmap(t.TRACE, mode="r", dtype="<f4")
    counts = [len(r[3]) for r in rows]
    work = ROOT / f"work-{n}.partial"
    features = ROOT / f"retrace-{n}.bin"
    local, chain = {}, {}
    metrics = {"local": [], "chain": []}
    shutil.copyfile(parent, work)

    def active(file, site):
        t.capture(file, rows, features, n, site)
        return arrays(np.memmap(features, dtype="<f4", mode="r"), counts)

    for index, (before, end, site) in enumerate(cfg["sites"]):
        w = weights[f"blk.{site}.ffn_down.weight"]
        if w.data_offset in local:
            raise ValueError("Repeated site")
        x, y = arrays(intact, counts, before)
        target = arrays(intact, counts, end)[1]
        raw, err = correction(gg, w, x, target - y)
        local[w.data_offset] = raw
        metrics["local"].append(err)
        if index:
            z, state = active(work, site)
            raw, err = correction(gg, w, z, target - state)
        chain[w.data_offset] = raw
        metrics["chain"].append(err)
        with work.open("r+b") as fp:
            fp.seek(w.data_offset)
            if fp.write(raw) != w.n_bytes:
                raise ValueError("Short repair")
        print(
            "Fit",
            n,
            before,
            end,
            round(metrics["local"][-1], 4),
            round(err, 4),
            flush=True,
        )
    if next(iter(local.values())) != next(iter(chain.values())) or local == chain:
        raise ValueError("Unmatched corrections")
    files = {}
    replay = {}
    for mode, changes in (("local", local), ("chain", chain)):
        arm = mode + str(n)
        dest = path(arm)
        sha = write_file(parent, dest, changes)
        if mode == "chain" and sha != checksum(work):
            raise ValueError("Training and final bytes differ")
        final = gg.GGUFReader(str(dest))
        if any(bytes(final.data[k : k + len(v)]) != v for k, v in changes.items()):
            raise ValueError("Reload failed")
        state = active(dest, site)[1]
        replay[mode] = float(np.linalg.norm(target - state) / np.linalg.norm(target))
        files[arm] = {
            "sha256": sha,
            "bytes": dest.stat().st_size,
            "parameters": fit.expected(n),
        }
        print("Replayed", arm, replay[mode], flush=True)
    if checksum(parent) != cfg["source"]["sha256"]:
        raise ValueError("Original changed")
    work.unlink()
    features.unlink()
    return {"files": files, "errors": metrics, "replay": replay}


def validate(n, cfg, data):
    files = data["files"]
    errors = data["errors"]
    if (
        set(files) != {k for k, v in ARMS.items() if v == n}
        or len({r["sha256"] for r in [cfg["source"], *files.values()]}) != 3
        or set(errors) != {"local", "chain"}
        or set(data["replay"]) != set(errors)
        or any(
            len(v) != len(cfg["sites"]) or not all(0 <= x < math.inf for x in v)
            for v in errors.values()
        )
        or errors["local"][0] != errors["chain"][0]
        or not all(0 <= x < math.inf for x in data["replay"].values())
    ):
        raise ValueError("Unexpected repair pair")
    for rec in files.values():
        if rec["bytes"] != cfg["source"]["bytes"] or rec["parameters"] != fit.expected(
            n
        ):
            raise ValueError("Unmatched size")


def checked(arm):
    n = ARMS[arm]
    cfg = config(n)
    doc = read(marker(n))
    data = doc["data"]
    if cfg != doc["config"] or doc["digest"] != digest(data):
        raise ValueError("Changed repair")
    validate(n, cfg, data)
    for k, rec in data["files"].items():
        if path(k).stat().st_size != rec["bytes"] or checksum(path(k)) != rec["sha256"]:
            raise ValueError("Changed replay file")
    return data["files"]


def run(n):
    os.environ["LD_LIBRARY_PATH"] = (
        str(t.j.g.t.r.test.t.BIN) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    )
    rows = t.checked()
    cfg = config(n)
    data = repair(n, cfg, rows)
    validate(n, cfg, data)
    if config(n) != cfg or t.checked() != rows:
        raise ValueError("Changed inputs")
    write(marker(n), {"config": cfg, "digest": digest(data), "data": data})
    checked("chain" + str(n))
    print("Verified", n)


if __name__ == "__main__":
    run(int(sys.argv[1]))
