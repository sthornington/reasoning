"""Distill the same supervised decisions directly in the narrower student."""

import argparse
import math

import state_bridge as b
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s = b.s
ROOT = b.ROOT / "native"
FILES = {
    "native-steps": "1.71B, trained steps",
    "native-answers": "1.71B, trained answers",
}
STREAM = {
    "stream-fold-change": "1.71B, paired change",
    "stream-fold-common": "1.71B, pair average",
    "stream-fold-both": "1.71B, full residual",
}
STREAM_DONE = ROOT / "stream" / "complete.json"
BALANCE = {
    "contrast-fold-weighted": "1.71B, weighted contrasts",
    "contrast-fold-rotated": "1.71B, rotated contrasts",
}
DEPLOYED = {**FILES, **STREAM, **BALANCE}
NARROW = {**b.FILES, **DEPLOYED}


def marker(k):
    if k in BALANCE:
        import stream_balance

        return stream_balance.marker(True)
    if k in STREAM:
        return STREAM_DONE
    if k not in FILES:
        raise ValueError("Unknown native fit")
    return ROOT / k / "fit.json"


def path(k):
    if k in STREAM or k in BALANCE:
        return marker(k).with_name(k + ".gguf")
    return marker(k).with_name("down.gguf")


def config(k):
    marker(k)
    arm = k.removeprefix("native-")
    wide = s.checked(arm)
    return {
        "version": 1,
        "origin": s.spec(arm),
        "lessons": wide["batches"],
        "arm": arm,
        "base": b.fold.checked(b.BASE)["sha256"],
        "width": b.fold.WIDTH,
    }


def run(k):
    import torch

    cfg = config(k)
    reference = b.checked()
    marker(k).parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), b.narrow(b.config()) as (engine, g):
        batches, panels = s.tokenize(engine, s.lessons.lessons())
        if digest(batches) != cfg["lessons"]:
            raise ValueError("Changed calibration lessons")
        before = b.effects(engine, panels)
        if [s.summary(v) for v in before] != reference["scores"][b.BASE]:
            raise ValueError("Different starting point")
        result, losses = s.fit(engine, cfg["arm"], batches, width=cfg["width"])
        with s.d.install(engine, result):
            active = b.effects(engine, panels)
        exported = s.d.export(g, path(k), result)
        with s.d.install(engine, exported):
            if not torch.equal(active, b.effects(engine, panels)):
                raise ValueError("Reload changed decisions")
        if not torch.equal(before, b.effects(engine, panels)):
            raise ValueError("Failed rollback")
        data = {
            "sha256": checksum(path(k)),
            "bytes": path(k).stat().st_size,
            "losses": losses,
            "scores": [s.summary(v) for v in active],
        }
    if cfg != config(k):
        raise ValueError("Inputs changed")
    validate(k, data)
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    print(k, "verified", data["bytes"], flush=True)


def validate(k, data):
    if (
        data["bytes"] != path(k).stat().st_size
        or data["sha256"] != checksum(path(k))
        or data["bytes"] != b.path("map-pair").stat().st_size
        or len(data["losses"]) != s.lessons.STEPS
        or any(v < 0 or not math.isfinite(v) for v in data["losses"])
        or len(data["scores"]) != 2
        or any(len(group) != 2 for group in data["scores"])
        or any(
            len(v["margin"]) != 16
            or not all(map(math.isfinite, v["margin"]))
            or not 0 <= v["both"] <= 16
            for group in data["scores"]
            for v in group
        )
    ):
        raise ValueError("Different file or invalid fit")


def checked(k):
    if k in BALANCE:
        import stream_balance

        return stream_balance.checked(True)["edits"][k]
    if k in STREAM:
        import paired_stream

        return paired_stream.checked(folded=True)["edits"][k]
    doc = read(marker(k))
    if config(k) != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Modified fit")
    validate(k, doc["data"])
    return doc["data"]


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "state-fit-" + k,
            marker(k),
            ("./torch-run", "state_native.py", k),
            (b.DONE, s.marker(k.removeprefix("native-"))),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=FILES)
    run(parser.parse_args().arm)
