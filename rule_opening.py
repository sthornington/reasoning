"""Forecast the first token of tool trials by replaying just the final 24 channels."""

import math

import rule_compose_trial as trial
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

codes, gate, mix = trial.codes, trial.gate, trial.mix
DONE = mix.ROOT / "opening.json"
ORDER = ("repacked", mix.BOTH, *trial.STUDIES)
TOKENS = ("facts", "web", "YES", "NO")


def job():
    from campaign import Work

    return Work(
        "rule-opening",
        DONE,
        ("./torch-run", "rule_opening.py"),
        (gate.DONE, codes.DONE, trial.mute.DONE),
    )


def config():
    a, b = read(gate.DONE), read(codes.DONE)
    m = read(mix.DONE)
    if (
        a["config"]["parent"] != b["config"]["parent"]
        or b["config"]["parent"] != m["data"]["sha256"]
    ):
        raise ValueError("Different parent")
    return {
        "version": 1,
        "gate": a["digest"],
        "columns": b["digest"],
        "order": list(ORDER),
        "check": a["data"]["openings"],
        "tokens": codes.STARTS,
        "prompts": a["config"]["check"],
    }


def replay(residual, products, columns, u):
    """Compare four tokens before the common positive RMS divisor."""
    import torch

    base = products[mix.BOTH] @ columns[mix.BOTH].T
    common = residual - base
    entries = {}
    for k in ORDER:
        term = products[k] @ columns[k].T
        logits = (common + term) @ u.T
        if k == mix.BOTH and not torch.allclose(
            logits, residual @ u.T, rtol=1e-9, atol=1e-9
        ):
            raise ValueError("Failed activation restoration")
        margin = term @ (u[1] - u[0])
        entries[k] = {"choice": logits.argmax(1).tolist(), "gap": margin.tolist()}
    return entries


def calculate(gg, cfg):
    import numpy as np
    import torch

    import bit_tensors

    torch.set_num_threads(2)
    if checksum(gate.CACHE) != cfg["check"]:
        raise ValueError("Changed activations")
    with np.load(gate.CACHE, allow_pickle=False) as cache:
        x, product, residual = (
            torch.from_numpy(cache[k]).double() for k in ("x", "product", "residual")
        )
    if (
        x.shape != residual.shape
        or x.shape != (240, 3072)
        or product.shape != (240, 24)
    ):
        raise ValueError("Unexpected final states")
    checks = {**gate.checked()["files"], **codes.checked()["files"]}
    source = gg.GGUFReader(str(mix.OUTPUT))
    settings = read(codes.DONE)["config"]
    if checksum(mix.OUTPUT) != settings["parent"]:
        raise ValueError("Changed parent file")
    ids = settings["rows"]
    u = torch.from_numpy(codes.inputs(gg, source, settings)[:4])
    base = gate.b.p.values(source)

    def get(t):
        return bit_tensors.decode(t, "cpu").double()

    up = x @ get(base[1])[ids].T
    old_gate = x @ get(base[0])[ids].T
    old_down = get(base[2])[:, ids]

    def activation(z):
        # Match the separate bfloat16 GEMMs and SiLU of the instrumented model.
        return (torch.nn.functional.silu(z.bfloat16()) * up.bfloat16()).double()

    error = float((activation(old_gate) - product).norm() / product.norm())
    if not 0 <= error < 0.05:
        raise ValueError(f"Product replay error {error}")
    acts = dict.fromkeys(ORDER, product)
    downs = dict.fromkeys(ORDER, old_down)
    acts["repacked"] = torch.zeros_like(product)
    for k, study in trial.STUDIES.items():
        path = study.path(k)
        if checksum(path) != checks[k]:
            raise ValueError("Changed file")
        weights = gate.b.p.values(gg.GGUFReader(str(path)))
        if k in gate.METHODS:
            acts[k] = activation(x @ get(weights[0])[ids].T)
        else:
            downs[k] = get(weights[2])[:, ids]
    return {"error": error, "rows": replay(residual, acts, downs, u)}


def validate(data):
    if set(data["rows"]) != set(ORDER) or not 0 <= data["error"] < 0.05:
        raise ValueError("Unverified forecasts")
    for key, v in data["rows"].items():
        if (
            len(v["choice"]) != 240
            or len(v["gap"]) != 240
            or any(i not in range(4) for i in v["choice"])
            or any(not math.isfinite(x) for x in v["gap"])
            or (key == "repacked" and any(v["gap"]))
        ):
            raise ValueError("Invalid score rows")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Forecast drift")
    validate(doc["data"])
    return doc["data"]


def run():
    import bit_tensors

    cfg = config()
    data = calculate(bit_tensors.library(), cfg)
    validate(data)
    if cfg != config():
        raise ValueError("Changed forecasts")
    if any(trial.marker(k, "tools").exists() for k in trial.STUDIES):
        raise ValueError("New deployments already evaluated")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified first action forecasts", checked()["error"])


if __name__ == "__main__":
    run()
