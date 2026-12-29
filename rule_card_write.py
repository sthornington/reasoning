"""Translate a selected missing-card readout into one static down-projection adapter."""

import sys

import rule_card_probe as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

trace = p.trace
BASE = "cross010"
ROOT = trace.root(BASE) / "rank-one"
DONE = ROOT / "files.json"
POLICIES = {
    "write4": (0, 4),
    "permuted4": (1, 4),
    "constant4": (2, 4),
    "opposite4": (0, -4),
    "write2": (0, 2),
    "write8": (0, 8),
}
LATE = {"late-" + k: v for k, v in POLICIES.items()}
LATE_DONE = ROOT / "final-files.json"
COUNT = 8448 + 3072


def job(late=False):
    from campaign import Work

    if late:
        import rule_card_path

        return Work(
            "rule-card-write-final",
            LATE_DONE,
            ("./torch-run", "rule_card_write.py", "final"),
            (p.marker(BASE), rule_card_path.marker("write4")),
        )
    return Work(
        "rule-card-write",
        DONE,
        ("./torch-run", "rule_card_write.py"),
        (p.marker(BASE),),
    )


def path(k):
    if k not in POLICIES and k not in LATE:
        raise ValueError("Unknown write")
    return ROOT / (k + ".gguf")


def config(late=False):
    site = p.checked(BASE)["selected"][0]
    if site != 26:
        raise ValueError("Expected physical block 13")
    return {
        "version": 1,
        "layer": 21 if late else site // 2,
        "probe": digest(read(p.marker(BASE))),
        "model": read(trace.marker(BASE))["config"]["model"],
        "policies": {k: list(v) for k, v in (LATE if late else POLICIES).items()},
        "penalty": p.PENALTY,
        "ids": [19267, 1488, 57445, 14089],
    }


def factors(x, head, rms):
    import numpy as np

    labels = (1 + p.labels()) / 2
    y = np.column_stack([labels, np.full(96, 0.5)])
    gram = x @ x.T
    gram.flat[::97] += np.trace(gram) * p.PENALTY / 96
    a = x.T @ np.linalg.solve(gram, y)
    target = np.array([float(rms), 0.0, 0.0, 0.0])
    direction = head.T @ np.linalg.solve(head @ head.T, target)
    if not np.allclose(head @ direction, target, atol=1e-7):
        raise ValueError("Bad write direction")
    return a, direction


def checked(k=None, *, late=False):
    if k is not None:
        late = k in LATE
    policies = LATE if late else POLICIES
    doc = read(LATE_DONE if late else DONE)
    files = doc["files"]
    if (
        doc["config"] != config(late)
        or digest(files) != doc["digest"]
        or set(files) != set(policies)
        or len({v["sha256"] for v in files.values()}) != len(files)
        or len({v["bytes"] for v in files.values()}) != 1
    ):
        raise ValueError("Changed write")
    for key in policies if k is None else (k,):
        if (
            checksum(path(key)) != files[key]["sha256"]
            or path(key).stat().st_size != files[key]["bytes"]
            or files[key]["parameters"] != COUNT
        ):
            raise ValueError("Changed adapter")
    return files


def read_head(source, cfg):

    g = trace.b.x.chain.base.bit_tensors.library()
    if checksum(source) != cfg["model"]:
        raise ValueError("Wrong base")
    f = g.GGUFReader(str(source))
    weights = {w.name: w for w in f.tensors}
    inp = weights["token_embd.weight"]
    if "output.weight" in weights or int(inp.tensor_type) != 14:
        raise ValueError("Expected tied token table")
    head = g.dequantize(
        inp.data.reshape(131072, -1)[cfg["ids"]], inp.tensor_type
    ).astype("d")
    head *= weights["output_norm.weight"].data.ravel()
    return g, head


def export_factor(g, file, layer, x, a, d):
    import numpy as np
    import torch

    import down_lora

    # Balance magnitudes to preserve precision in both FP16 factors.
    s = np.sqrt(np.linalg.norm(d) / np.linalg.norm(a))
    first = torch.from_numpy((a * s).reshape(1, -1)).half()
    last = torch.from_numpy((d / s).reshape(-1, 1)).half()
    loaded = down_lora.export(g, file, [(first, last)], layers=[layer], alpha=1)
    aa, bb = [v.double().numpy() for v in loaded[0]]
    intended = (x @ a[:, None]) @ (d[None, :])
    effective = x @ aa.T @ bb.T
    error = float(np.linalg.norm(effective - intended) / np.linalg.norm(intended))
    if not 0 <= error < 0.01:
        raise ValueError("Excessive rounding")
    info = {
        "sha256": checksum(file),
        "bytes": file.stat().st_size,
        "parameters": aa.size + bb.size,
        "error": error,
    }
    return info


def run(late=False):
    import numpy as np

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(late)
    source = trace.t.study(BASE).path(BASE)
    g, head = read_head(source, cfg)
    tracefile = trace.root(BASE) / "features.bin"
    if checksum(tracefile) != read(trace.marker(BASE))["data"]["trace"]:
        raise ValueError("Changed fit features")
    features = np.memmap(tracefile, mode="r", dtype="<f4").reshape(
        trace.COUNT, 22, trace.STRIDE
    )[:96]
    x = features[:, cfg["layer"], :8448].astype("d")
    denom = np.median(
        np.sqrt(np.mean(features[:, -1, 8448:].astype("d") ** 2, axis=1) + 1e-5)
    )
    a, d = factors(x, head, denom)
    files = {}
    for k, (col, gain) in (LATE if late else POLICIES).items():
        files[k] = export_factor(g, path(k), cfg["layer"], x, a[:, col], d * gain)
        print("Verified", k, files[k]["bytes"], round(files[k]["error"], 6))
    if checksum(source) != cfg["model"] or cfg != config(late):
        raise ValueError("Changed inputs")
    write(
        LATE_DONE if late else DONE,
        {"config": cfg, "files": files, "digest": digest(files)},
    )
    checked(late=late)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["final"]):
        raise ValueError("Unexpected site")
    run(bool(sys.argv[1:]))
