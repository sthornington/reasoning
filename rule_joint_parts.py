"""Check the separate effects of attention and feed-forward updates on complete replies."""

import rule_joint_isolate as singles
from binding_portable import checksum
from channel_transfer import write_file
from inquiry import write
from skills_probe import digest
from width_study import read

fit = singles.fit
ROOT = fit.ROOT / "parts"
DONE = ROOT / "edits.json"
KEYS = {"attn": "attn_output", "ffn": "ffn_down"}
EDITS = {
    k + str(i): (i, [k] if k != "both" else list(KEYS))
    for k in ("attn", "ffn", "both")
    for i in (14, 19)
}
ARMS = dict.fromkeys(EDITS, 0)


def job():
    import rule_joint_trial as trial
    from campaign import Work

    return Work(
        "rule-joint-parts",
        DONE,
        ("./torch-run", "rule_joint_parts.py"),
        tuple(trial.marker(k, "direct") for k in singles.ARMS),
    )


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected ablation")
    return ROOT / (arm + ".gguf")


def names(k):
    i, fields = EDITS[k]
    return [f"blk.{i}.{KEYS[f]}.weight" for f in fields]


def config():
    return {
        "version": 1,
        "source": singles.config()["source"],
        "targets": {k: names(k) for k in ARMS},
    }


def checked(arm=None):
    doc = read(DONE)
    cfg = config()
    files = doc["files"]
    if (
        cfg != doc["config"]
        or digest(files) != doc["digest"]
        or set(files) != set(ARMS)
        or len({r["sha256"] for r in files.values()} | {cfg["source"]}) != 7
    ):
        raise ValueError("Unexpected weight edits")
    for k in ARMS if arm is None else (arm,):
        rec = files[k]
        if (
            rec["bytes"] != fit.PARENT_BYTES
            or rec["parameters"] != fit.TOTAL
            or path(k).stat().st_size != rec["bytes"]
            or checksum(path(k)) != rec["sha256"]
        ):
            raise ValueError("Changed weight edit")
    return files


def run():
    import numpy as np

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    source = singles.path("repeat")
    if checksum(source) != cfg["source"]:
        raise ValueError("Unexpected intact file")
    gg = fit.base.bit_tensors.library()
    q = gg.GGUFReader(str(source))
    by_name = {t.name: t for t in q.tensors}
    files = {}
    for k in ARMS:
        changes = {}
        for name in names(k):
            w = by_name[name]
            typ, width = (12, 4096) if "attn_output" in name else (11, fit.WIDTH)
            if (
                int(w.tensor_type) != typ
                or int(w.n_elements) != 3072 * width
                or not np.any(w.data)
            ):
                raise ValueError("Unexpected projection")
            changes[w.data_offset] = bytes(w.n_bytes)
        if len(changes) != len(names(k)):
            raise ValueError("Repeated offset")
        sha = write_file(source, path(k), changes)
        reader = gg.GGUFReader(str(path(k)))
        targets = {t.name: t for t in reader.tensors}
        for name in names(k):
            t = targets[name]
            raw = gg.dequantize(t.data.reshape(3072, -1), t.tensor_type)
            if np.any(raw) or raw.size != t.n_elements:
                raise ValueError("Nonzero output")
        files[k] = {
            "bytes": path(k).stat().st_size,
            "parameters": fit.TOTAL,
            "sha256": sha,
        }
        print("Verified zeros", k, flush=True)
    if checksum(source) != cfg["source"] or cfg != config():
        raise ValueError("Changed source")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()


if __name__ == "__main__":
    run()
