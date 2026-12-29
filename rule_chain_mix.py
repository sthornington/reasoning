"""Cross three fitted down projections at fixed depth with both endpoint checks."""

import rule_chain_fit as chain
from binding_portable import checksum
from channel_transfer import write_file
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = chain.ROOT / "cross"
DONE = ROOT / "files.json"
ORIGINAL = (12, 16, 18)
ARMS = {f"cross{i:03b}": 4 for i in range(1, 7)}
ALL = ("local4", *ARMS, "chain4")


def path(arm):
    if arm not in ARMS:
        raise ValueError("Expected a mixed file")
    return ROOT / (arm + ".gguf")


def job():
    import rule_joint_trial as trial
    from campaign import Work

    return Work(
        "rule-chain-mix",
        DONE,
        ("./torch-run", "rule_chain_mix.py"),
        tuple(trial.marker(k, "direct") for k in ("local4", "chain4")),
    )


def config():
    parent = read(chain.marker(4))
    cfg = parent["config"]
    if (
        cfg != chain.config(4)
        or cfg["sites"] != [[7, 8, 7], [12, 13, 11], [16, 17, 14], [18, 19, 15]]
        or digest(parent["data"]) != parent["digest"]
    ):
        raise ValueError("Unexpected four-block sources")
    return {
        "version": 1,
        "record": parent["digest"],
        "sources": parent["data"]["files"],
        "targets": [f"blk.{site}.ffn_down.weight" for _, _, site in cfg["sites"][1:]],
    }


def edges(j):
    if j not in (0, 1, 2):
        raise ValueError("Expected one of three switches")
    bit = 1 << (2 - j)
    return [(ALL[i], ALL[i | bit]) for i in range(8) if not i & bit]


def checked(arm=None):
    doc = read(DONE)
    files = doc["files"]
    cfg = config()
    if (
        cfg != doc["config"]
        or digest(files) != doc["digest"]
        or set(files) != set(ARMS)
        or len({v["sha256"] for v in [*files.values(), *cfg["sources"].values()]}) != 8
    ):
        raise ValueError("Altered replacements")
    for k in ARMS if arm is None else (arm,):
        info = files[k]
        if (
            info["parameters"] != chain.fit.expected(4)
            or info["bytes"] != cfg["sources"]["local4"]["bytes"]
            or path(k).stat().st_size != info["bytes"]
            or checksum(path(k)) != info["sha256"]
        ):
            raise ValueError("Unexpected cross")
    return files


def run():
    import numpy as np

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    sources = chain.checked("local4")
    gg = chain.base.bit_tensors.library()
    parent = chain.path("local4")
    src, other = (gg.GGUFReader(str(chain.path(k))) for k in ("local4", "chain4"))
    chunks = {}
    if src.data_offset != other.data_offset or not np.array_equal(
        src.data[: src.data_offset], other.data[: other.data_offset]
    ):
        raise ValueError("Inconsistent directories")
    for a, b in zip(src.tensors, other.tensors, strict=True):
        if a.name != b.name or a.data_offset != b.data_offset or a.n_bytes != b.n_bytes:
            raise ValueError("Inconsistent tensors")
        if not np.array_equal(a.data, b.data):
            chunks[a.name] = (a.data_offset, b.data.tobytes())
    if set(chunks) != set(cfg["targets"]):
        raise ValueError("Unexpected source difference")
    files = {}
    for i, k in enumerate(ALL[1:], 1):
        dest = path(k) if k in ARMS else ROOT / "replay.gguf"
        patch = dict(
            chunks[name]
            for name, bit in zip(cfg["targets"], f"{i:03b}", strict=True)
            if bit == "1"
        )
        sha = write_file(parent, dest, patch)
        if k == "chain4":
            if sha != sources[k]["sha256"]:
                raise ValueError("Endpoint replay failed")
            dest.unlink()
        else:
            files[k] = {**sources["local4"], "sha256": sha}
            print("Verified", k, flush=True)
    if sources != chain.checked("local4") or cfg != config():
        raise ValueError("Parents changed")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()


if __name__ == "__main__":
    run()
