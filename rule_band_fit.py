"""Export and independently replay the selected Q3_K groups without unpacking."""

import rule_band as b
from binding_portable import checksum
from channel_transfer import write_file
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = b.ROOT
DONE = ROOT / "files.json"
ARMS = b.ARMS


def job():
    from campaign import Work

    return Work(
        "rule-band-fit", DONE, (*b.job().command[:-1], "rule_band_fit.py"), (b.SCAN,)
    )


def path(arm):
    if arm not in ARMS:
        raise ValueError("Missing band file")
    return ROOT / (arm + ".gguf")


def splice(base, donor, mask):
    if len(base) != b.SIZE or len(donor) != b.SIZE or not 0 <= mask <= b.FULL:
        raise ValueError("Wrong packed layer")
    result = bytearray(base)
    for j in range(b.GROUPS):
        if not mask & (1 << j):
            continue
        for i in range(j * b.UNIT, b.SIZE, b.GROUPS * b.UNIT):
            result[i : i + b.UNIT] = donor[i : i + b.UNIT]
    return bytes(result)


def config(scan):
    return {
        "version": 1,
        "scan": digest(scan),
        "choices": scan["choices"]["masks"],
        "sources": scan["config"]["sources"],
        "offset": scan["data"]["offset"],
    }


def extract(file, offset):
    with file.open("rb") as fp:
        fp.seek(offset)
        data = fp.read(b.SIZE)
        if len(data) != b.SIZE:
            raise ValueError("Short layer")
        return data


def export(cfg):
    first, other = (b.x.path(k) for k in (b.BASE, b.DONOR))
    offset = cfg["offset"]
    left, right = (extract(k, offset) for k in (first, other))
    if splice(left, right, b.FULL) != right or splice(left, right, 0) != left:
        raise ValueError("Endpoint mismatch")
    replay = ROOT / "full.gguf"
    if write_file(first, replay, {offset: right}) != cfg["sources"][b.DONOR]["sha256"]:
        raise ValueError("Additional differences outside the matrix")
    replay.unlink()
    info = {}
    for arm, mask in cfg["choices"].items():
        if mask.bit_count() != b.TAKE:
            raise ValueError("Unmatched channel count")
        patch = splice(left, right, mask)
        sha = write_file(first, path(arm), {offset: patch})
        if extract(path(arm), offset) != patch:
            raise ValueError("Packed readback failed")
        info[arm] = {**cfg["sources"][b.BASE], "sha256": sha}
        print("Exported", arm, flush=True)
    return info


def identities(cfg):
    return {b.BASE: 0, b.DONOR: b.FULL, **cfg["choices"]}


def verify(scan, doc):
    cfg = config(scan)
    if doc["config"] != cfg or digest([doc["files"], doc["replay"]]) != doc["digest"]:
        raise ValueError("Changed group exports")
    files = doc["files"]
    if set(files) != set(ARMS) or set(doc["replay"]) != set(identities(cfg)):
        raise ValueError("Missing group files")
    results = doc["replay"]
    for k, mask in identities(cfg).items():
        if k in ARMS:
            info = files[k]
            base = cfg["sources"][b.BASE]
            if (
                info["parameters"] != base["parameters"]
                or info["bytes"] != base["bytes"]
                or info["sha256"] in {s["sha256"] for s in cfg["sources"].values()}
            ):
                raise ValueError("Unmatched deployment")
        elif results[k][:96] != scan["data"]["values"][str(mask)]:
            raise ValueError("Endpoint training replay failed")
        if len(results[k]) != 288:
            raise ValueError("Incomplete replay")
    for a in ARMS:
        for z in ARMS:
            if (cfg["choices"][a] == cfg["choices"][z]) != (
                files[a]["sha256"] == files[z]["sha256"]
            ):
                raise ValueError("Unexpected file collision")
    return files


def checked(arm=None):
    doc = read(DONE)
    files = verify(b.checked(), doc)
    for k in ARMS if arm is None else (arm,):
        if (
            checksum(path(k)) != files[k]["sha256"]
            or path(k).stat().st_size != files[k]["bytes"]
        ):
            raise ValueError("Changed file")
    return files


def run():
    scan = b.checked()
    cfg = config(scan)
    for k in cfg["sources"]:
        b.x.checked(k)
    files = export(cfg)
    train, hold = b.training()
    panel = train + hold
    masks = identities(cfg)
    first, other = (b.x.path(k) for k in (b.BASE, b.DONOR))
    live = b.probe(first, other, panel, list(dict.fromkeys(masks.values())), "joint")
    if live["offset"] != cfg["offset"] or live["ids"] != scan["data"]["ids"]:
        raise ValueError("Changed native measurement")
    results = {}
    for k, mask in masks.items():
        saved = b.x.path(k) if k in cfg["sources"] else path(k)
        rerun = b.probe(saved, saved, panel, [0], "reload-" + k)
        data = rerun["values"]["0"]
        if (
            data != live["values"][str(mask)]
            or live["offset"] != rerun["offset"]
            or live["ids"] != rerun["ids"]
        ):
            raise ValueError("Reload did not reproduce intervention")
        results[k] = data
        print("Replayed", k, len(data), flush=True)
    for k in cfg["sources"]:
        b.x.checked(k)
    doc = {
        "config": cfg,
        "files": files,
        "replay": results,
        "digest": digest([files, results]),
    }
    verify(b.checked(), doc)
    for k in ARMS:
        if checksum(path(k)) != files[k]["sha256"]:
            raise ValueError("Reloaded model changed")
    write(DONE, doc)
    checked()
    print("Verified exported replacements")


if __name__ == "__main__":
    run()
