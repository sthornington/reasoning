"""Cross-width transfer of a frozen direction into a narrower feed-forward projection."""

import math

import rule_compact as small
import rule_vote_span as study
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

PARENT = small.ARMS[0]
ROOT = study.ROOT / "compact"
DONE = ROOT / "fit.json"
ARMS = ("span138-transfer", "span138-reverse", "span138-weight", "span138-local")
reset = "span138-origin"
CONTROLS = {a: (PARENT, *(b for b in ARMS if b != a)) for a in ARMS}


def path(arm):
    if arm not in ARMS:
        raise ValueError("Invalid direction")
    return ROOT / (arm + ".gguf")


def model(arm):
    path(arm)
    return small.model(PARENT)


def job():
    import rule_vote_port_inputs as inp
    from campaign import Work

    return Work(
        "vote-port-fit",
        DONE,
        ("./torch-run", "rule_vote_port.py"),
        (inp.DONE, study.DONE),
    )


def config():
    import rule_vote_port_inputs as inp

    return {
        "version": 1,
        "arms": list(ARMS),
        "old": read(study.DONE)["digest"],
        "inputs": digest(read(inp.DONE)),
        "width": inp.WIDTH,
        "baseline": read(small.DONE)["digest"],
        "ridge": study.RIDGE,
    }


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    files = data["files"]
    parent = read(small.DONE)["data"]["files"][PARENT]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(files) != set(ARMS)
        or data["gain"] != read(study.DONE)["data"]["gain"]
        or not -1 <= data["cosine"] <= 1
    ):
        raise ValueError("Wrong source direction or gain")
    seen = {parent["sha256"]}
    for arm, info in files.items():
        if (
            info["sha256"] in seen
            or checksum(path(arm)) != info["sha256"]
            or any(info[k] != parent[k] for k in small.COST)
            or path(arm).stat().st_size != info["adapter"]
            or info["bytes"] != model(arm).stat().st_size + info["adapter"]
            or not all(
                0 <= info[k] < math.inf for k in ("weight_error", "activation_error")
            )
        ):
            raise ValueError("Changed compact deployment")
        seen.add(info["sha256"])
    return data


def directions(original, local):
    return [(original, True), (-original, True), (original, False), (local, True)]


def run():
    import numpy as np

    import bit_tensors
    import rule_vote_port_inputs as inp
    import rule_vote_trace as tr

    cfg = config()
    inp.checked()
    tr.checked()
    parent = small.records()["files"][PARENT]
    if (
        checksum(inp.BASE) != parent["model"]
        or checksum(inp.ADAPTER) != parent["sha256"]
    ):
        raise ValueError("Wrong compact model")
    gain = study.records()["gain"]
    indices = study.rank.records()["screen"]["indices"]
    original = gain * study.direction(indices)
    local = gain * study.direction(indices, inp.RESIDUAL)
    norms = [float(np.linalg.norm(u)) for u in (original, local)]
    cosine = float(original @ local / math.prod(norms))
    print("Frozen scale", gain, "cosine", cosine, "norms", norms)
    final, g = study.covariance(inp)
    a, stats = study.key(final, g, indices)
    gram = g.cpu().numpy()
    gg = bit_tensors.library()
    old = gg.GGUFReader(str(inp.ADAPTER))
    tensors = {x.name: x.data.copy() for x in old.tensors}
    first, second = (study.PREFIX + suffix for suffix in ("a", "b"))
    oa, ob = tensors[first].astype("d"), tensors[second].astype("d")
    if (
        oa.shape != (4, inp.WIDTH)
        or ob.shape != (study.HIDDEN, 4)
        or float(old.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8
    ):
        raise ValueError("Wrong original rank or scale")
    target_a = np.vstack([oa, a])
    files = {}
    for arm, (direction, weighted) in zip(
        ARMS, directions(original, local), strict=True
    ):
        target_b = np.column_stack([2 * ob, direction])
        x, y = study.folded(target_a, target_b, gram if weighted else None)
        x = np.ascontiguousarray(x, dtype="f2")
        y = np.ascontiguousarray(y, dtype="f2")
        if any(not np.isfinite(z).all() or not z.any() for z in (x, y)):
            raise ValueError("Invalid compact factors")
        study.rank.save_adapter(gg, path(arm), {**tensors, first: x, second: y}, 32)
        left = x.astype("d")
        right = 2 * y.astype("d")
        files[arm] = {
            **{k: parent[k] for k in small.COST},
            "sha256": checksum(path(arm)),
            "activation_error": study.residual(left, right, target_a, target_b, gram),
            "weight_error": study.residual(left, right, target_a, target_b, None),
        }
        print(arm, path(arm).stat().st_size, files[arm]["activation_error"])
    data = {
        "gain": gain,
        "cosine": cosine,
        "norms": norms,
        "calibration": stats,
        "files": files,
    }
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)


if __name__ == "__main__":
    run()
