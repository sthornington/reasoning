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
        "local_precision": ["highest", "high"],
        "control": control["sha256"],
    }


def paths():
    return {j.BASE: j.t.path(cross.HI), j.JOINT: m.path(JOINT), j.SIGN: m.path(SIGN)}


def prior_local(*args):
    """Replay the old report with its original matrix precision, on the same tensors."""
    import torch

    current = torch.get_float32_matmul_precision()
    if current != "highest":
        raise ValueError("Channel selection precision changed")
    try:
        torch.set_float32_matmul_precision("high")
        return j.d.local_losses(*args)
    finally:
        torch.set_float32_matmul_precision(current)


def validate(data, cfg):
    j.validate(data, cfg, paths=paths())
    original = j.d.checked(cross.HI)
    actual = data["files"][j.BASE]
    for key in ("sha256", "indices", "parameters", "bytes", "losses", "unpacked"):
        if actual[key] != original[key]:
            raise ValueError("Wider control did not reproduce " + key)
    if actual["prior_local"] != original["local"]:
        raise ValueError(
            "Wider control did not reproduce the original local calculation"
        )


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
            data = j.deploy(
                engine, gg, cfg, destinations=destinations, control_check=prior_local
            )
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
