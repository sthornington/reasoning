"""Intervene on block 11 in place and after removing block 6."""

import rule_span_cross as cube
from binding_portable import checksum
from channel_transfer import write_file
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = cube.ROOT / "eleven"
DONE = ROOT / "files.json"
PARENTS = {"repeat": "omit11", "omit6": "span2"}
BRANCHES = {
    "attention": ("attn_output",),
    "feed": ("ffn_down",),
    "joint": ("attn_output", "ffn_down"),
}
EDITS = {k + "-" + branch + "11": (k, branch) for k in PARENTS for branch in BRANCHES}
ARMS = {k: len(cube.CELLS[parent]) for k, (parent, _) in EDITS.items()}


def layer(parent):
    if parent not in PARENTS:
        raise ValueError("Unknown background")
    return 11 - len(cube.CELLS[parent])


def names(k):
    parent, branch = EDITS[k]
    return [f"blk.{layer(parent)}.{v}.weight" for v in BRANCHES[branch]]


def path(k):
    if k not in ARMS:
        raise ValueError("Unknown intervention")
    return ROOT / (k + ".gguf")


def job():
    import rule_joint_trial as t
    from campaign import Work

    return Work(
        "rule-eleven",
        DONE,
        ("./torch-run", "rule_eleven.py"),
        tuple(t.marker(x, "direct") for pair in PARENTS.items() for x in pair),
    )


def config():
    files = {}
    for k, p in (("repeat", cube.intact.DONE), ("omit6", cube.DONE)):
        doc = read(p)
        if digest(doc["files"]) != doc["digest"]:
            raise ValueError("Changed source file")
        files[k] = doc["files"][k]
        if sorted(cube.CELLS[k] + [11]) != cube.CELLS[PARENTS[k]]:
            raise ValueError("Unexpected layout")
    return {"version": 1, "sources": files, "targets": {k: names(k) for k in ARMS}}


def checked(arm=None):
    cfg = config()
    doc = read(DONE)
    files = doc["files"]
    if (
        doc["config"] != cfg
        or set(files) != set(ARMS)
        or digest(files) != doc["digest"]
        or len({v["sha256"] for v in (*files.values(), *cfg["sources"].values())})
        != len(ARMS) + len(PARENTS)
    ):
        raise ValueError("Incomplete or duplicate edits")
    for k in ARMS if arm is None else (arm,):
        rec = files[k]
        ref = cfg["sources"][EDITS[k][0]]
        if (
            rec["bytes"] != ref["bytes"]
            or rec["parameters"] != ref["parameters"]
            or path(k).stat().st_size != rec["bytes"]
            or checksum(path(k)) != rec["sha256"]
        ):
            raise ValueError("Altered intervention")
    return files


def run():
    import numpy as np

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    files = {}
    gg = cube.fit.base.bit_tensors.library()
    for parent, ref in cfg["sources"].items():
        source = cube.path(parent)
        if checksum(source) != ref["sha256"]:
            raise ValueError("Changed donor")
        q = gg.GGUFReader(str(source))
        original = {t.name: t for t in q.tensors}
        for k, (background, _) in EDITS.items():
            if background != parent:
                continue
            changes = {}
            for name in names(k):
                t = original[name]
                kind, width = (
                    ("Q4_K", 4096) if "attn_output" in name else ("Q3_K", 8448)
                )
                if (
                    t.tensor_type.name != kind
                    or list(t.shape) != [width, 3072, 1, 1]
                    or not np.any(t.data)
                ):
                    raise ValueError("Unexpected matrix")
                changes[t.data_offset] = bytes(t.n_bytes)
            if len(changes) != len(names(k)):
                raise ValueError("Overlapping updates")
            sha = write_file(source, path(k), changes)
            book = gg.GGUFReader(str(path(k)))
            loaded = {t.name: t for t in book.tensors}
            if loaded.keys() != original.keys():
                raise ValueError("Changed inventory")
            for name in names(k):
                t = loaded[name]
                x = gg.dequantize(t.data.reshape(3072, -1), t.tensor_type)
                if np.any(x) or x.size != t.n_elements:
                    raise ValueError("Nonzero edit")
            files[k] = {
                "sha256": sha,
                "bytes": path(k).stat().st_size,
                "parameters": ref["parameters"],
            }
            print("Verified", k, flush=True)
        if checksum(source) != ref["sha256"]:
            raise ValueError("Donor changed during edit")
    if cfg != config():
        raise ValueError("Changed background")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()


if __name__ == "__main__":
    run()
