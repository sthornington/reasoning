"""Write the depth trajectories as stock GGUF files with unchanged surviving tensors."""

import rule_depth_fit as base
import rule_joint as j
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = j.ROOT
DONE = ROOT / "files.json"
TOTAL = 3244981248
BLOCK = 109320192
PAD = 96 * 3072 * 3
WIDTH = 8448
PARENT_BYTES = 1858489248
ARMS = {"joint2": 2, "joint4": 4, "frozen4": 4, "joint6": 6, "joint8": 8, "frozen8": 8}


def job():
    from campaign import Work

    return Work("rule-joint-fit", DONE, ("./torch-run", "rule_joint_fit.py"), (j.DONE,))


def path(arm):
    if arm not in ARMS:
        raise ValueError("Bad depth")
    return ROOT / (arm + ".gguf")


def layouts(history):
    paths = j.paths(history)
    result = {}
    for arm, n in ARMS.items():
        layout = sorted(paths[arm[:-1]][:n])
        if len(layout) != n:
            raise ValueError("Missing blocks")
        j.mask(layout)
        result[arm] = layout
    for n in (4, 8):
        if len(j.f.WIDE.intersection(result["joint" + str(n)])) != len(
            j.f.WIDE.intersection(result["frozen" + str(n)])
        ):
            raise ValueError("Unmatched precision")
    return result


def config():
    trial = j.checked()
    return {
        "version": 1,
        "record": digest(trial),
        "source": read(j.DONE)["config"]["source"],
        "layouts": layouts(trial["history"]),
    }


def expected(n):
    return TOTAL - n * BLOCK


def plan(q, layout):
    j.mask(layout)
    if (
        list(layout) != sorted(layout)
        or q.fields["mistral3.feed_forward_length"].contents() != WIDTH
        or sum(int(w.n_elements) for w in q.tensors) != TOTAL
    ):
        raise ValueError("Unexpected architecture")
    for i in j.BLOCKS:
        block = [x for x in q.tensors if x.name.startswith(f"blk.{i}.")]
        if (
            len(block) != 9
            or sum(int(x.n_elements) for x in block) != BLOCK
            or sum(int(x.n_bytes) for x in block)
            != (58877952 if i in j.f.WIDE else 58066944)
        ):
            raise ValueError("Unexpected block data")
    return base.directory_plan(
        q, lambda name: base.renumber(name, layout), len(layout), expected(len(layout))
    )


def validate(cfg, files):
    if set(files) != set(ARMS):
        raise ValueError("Missing file")
    for arm, n in ARMS.items():
        rec = files[arm]
        if (
            rec["parameters"] != expected(n)
            or not 0 < rec["bytes"] < PARENT_BYTES
            or rec["padding"] != PAD * (26 - n)
        ):
            raise ValueError("Wrong export shape")
        for other, m in ARMS.items():
            if (rec["bytes"] == files[other]["bytes"]) != (n == m) or (
                rec["sha256"] == files[other]["sha256"]
            ) != (cfg["layouts"][arm] == cfg["layouts"][other]):
                raise ValueError("Unmatched pair")


def checked(arm=None):
    doc = read(DONE)
    cfg = config()
    files = doc["files"]
    if cfg != doc["config"] or doc["digest"] != digest(files):
        raise ValueError("Changed depth trajectory")
    validate(cfg, files)
    for k in ARMS if arm is None else (arm,):
        if (
            path(k).stat().st_size != files[k]["bytes"]
            or checksum(path(k)) != files[k]["sha256"]
        ):
            raise ValueError("Changed export")
    return files


def run():
    cfg = config()
    parent = j.wide.config()[2]
    if parent.stat().st_size != PARENT_BYTES or checksum(parent) != cfg["source"]:
        raise ValueError("Changed file")
    gg = base.bit_tensors.library()
    q = gg.GGUFReader(str(parent))
    files = {}
    for arm, n in ARMS.items():
        directory = plan(q, cfg["layouts"][arm])
        info = base.write_model(gg, q, directory, {}, path(arm), drop=n)
        files[arm] = {**info, "parameters": expected(n), "padding": PAD * (26 - n)}
        print("Reopened", arm, expected(n), info["bytes"], flush=True)
    if cfg != config() or checksum(parent) != cfg["source"]:
        raise ValueError("Changed source")
    validate(cfg, files)
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()
    print("Verified", len(files))


if __name__ == "__main__":
    run()
