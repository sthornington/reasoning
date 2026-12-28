"""Repeat the existing channel interaction algorithm at 6,144 channels per layer."""

from pathlib import Path
from tempfile import TemporaryDirectory

import capacity_cross as cross
import channel_joint as j
from inquiry import write
from skills_probe import digest
from width_study import read

m = j.m
JOINT, SIGN = m.WIDE_JOINT
ROLES = {j.BASE: cross.HI, j.JOINT: JOINT, j.SIGN: SIGN}
DONE = j.ROOT / "wide.json"


def config():
    previous = j.checked()
    cfg = j.config()
    control = j.d.checked(cross.HI)
    if (
        control["width"] != j.b.WIDTH
        or control["parent"] != cfg["parent"]
        or control["positions"] != cfg["positions"]
        or control["quantizer"] != cfg["quantizer"]
    ):
        raise ValueError("Different source or calibration")
    return {
        **cfg,
        "width": control["width"],
        "bytes": control["bytes"],
        "parameters": control["parameters"],
        "prior": digest(previous),
        "control": control["sha256"],
    }


def paths():
    return {j.BASE: j.t.path(cross.HI), j.JOINT: m.path(JOINT), j.SIGN: m.path(SIGN)}


def validate(data, cfg):
    j.validate(data, cfg, paths=paths())
    original = j.d.checked(cross.HI)
    actual = data["files"][j.BASE]
    if any(
        actual[k] != original[k]
        for k in (
            "sha256",
            "indices",
            "parameters",
            "bytes",
            "losses",
            "unpacked",
            "local",
        )
    ):
        raise ValueError("The wider individual cut did not reproduce")


def checked():
    cfg = config()
    doc = read(DONE)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed wider exchange study")
    validate(doc["data"], cfg)
    return doc["data"]


def file(k):
    if k not in m.WIDE_JOINT:
        raise ValueError("Unknown wider deployment")
    return checked()["files"][{JOINT: j.JOINT, SIGN: j.SIGN}[k]]


def job():
    from campaign import Work

    return Work(
        "wide-selection",
        DONE,
        ("./torch-run", "channel_wide.py"),
        (j.DONE, j.d.marker(cross.HI)),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg = config()
    source = j.b.o.path(j.b.SOURCE)
    files = paths()
    if (
        m.checksum(source) != cfg["parent"]
        or m.checksum(files[j.BASE]) != cfg["control"]
    ):
        raise ValueError("Wrong source or individual control")
    with TemporaryDirectory(dir=m.ROOT) as folder:
        destinations = {**files, j.BASE: Path(folder) / "individual.gguf"}
        with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
            data = j.deploy(engine, gg, cfg, destinations=destinations)
        if m.checksum(destinations[j.BASE]) != cfg["control"]:
            raise ValueError("Wider control bytes differ")
    if (
        cfg != config()
        or m.checksum(source) != cfg["parent"]
        or any(m.checksum(files[k]) != v["sha256"] for k, v in data["files"].items())
    ):
        raise ValueError("An input or output changed")
    validate(data, cfg)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
