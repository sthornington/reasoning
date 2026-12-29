"""Compare a constrained scalar readout on openings outside its fit."""

import math

import rule_card_guard as guard
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

trace = guard.p.trace
DONE = guard.ROOT / "external.json"
PANELS = {k: v for k, v in guard.w.p.PANELS.items() if v[0] >= 96}


def job():
    from campaign import Work

    return Work(
        "rule-card-external",
        DONE,
        ("./torch-run", "rule_card_external.py"),
        (guard.DONE, trace.marker("repeat")),
    )


def config():
    files = guard.checked()
    return {
        "version": 1,
        "files": {k: v["sha256"] for k, v in files.items()},
        "source": digest(read(trace.marker("repeat"))),
        "panels": {k: list(v) for k, v in PANELS.items()},
    }


def checked():
    doc = read(DONE)
    data = doc["data"]
    if (
        doc["config"] != config()
        or digest(data) != doc["digest"]
        or set(data) != set(guard.ARMS)
        or any(
            set(a) != set(PANELS) or not all(0 <= v < math.inf for v in a.values())
            for a in data.values()
        )
    ):
        raise ValueError("Changed readout replication")
    return data


def ratios(x, old, new):
    import numpy as np

    if len(x) != 576 or old.shape != new.shape or old.shape != (1, x.shape[1]):
        raise ValueError("Unexpected sites")
    result = {}
    for name, (a, b) in PANELS.items():
        baseline = x[a:b] @ old.T
        after = x[a:b] @ new.T
        norm = np.linalg.norm(baseline)
        if not norm > 0:
            raise ValueError("Empty readout")
        result[name] = float(np.linalg.norm(after - baseline) / norm)
    return result


def run():
    import numpy as np

    cfg = config()
    source = trace.root("repeat") / "features.bin"
    if checksum(source) != trace.checked("repeat")["trace"]:
        raise ValueError("Changed capture")
    x = (
        np.memmap(source, dtype="<f4", mode="r")
        .reshape(576, 26, trace.STRIDE)[:, -1, :8448]
        .astype("d")
    )
    lib = trace.b.x.chain.base.bit_tensors.library()

    def factors(path):
        book = lib.GGUFReader(str(path))
        pieces = {t.name: t.data.astype("d") for t in book.tensors}
        return tuple(pieces["blk.25.ffn_down.weight.lora_" + s] for s in ("a", "b"))

    data = {}
    for k, (j, _) in guard.POLICIES.items():
        old, b = factors(guard.g.path(guard.PARENTS[j]))
        new, check = factors(guard.path(k))
        if not np.array_equal(b, check):
            raise ValueError("Changed direction")
        data[k] = ratios(x, old, new)
    if config() != cfg:
        raise ValueError("Changed deployment")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print(
        "Verified",
        len(data),
        "edits on",
        sum(b - a for a, b in PANELS.values()),
        "openings",
    )


def report():
    if not DONE.exists():
        return []
    data = checked()
    return [
        "### How well did the opening constraint transfer?",
        "",
        "The [independent opening check](ACTIVATIONS.md#does-opening-protection-generalize-beyond-the-fitted-commands) compares the actual scalar response on new displays relative to each parent. Values are the root mean square change divided by the parent’s root mean square response on that panel. A value of one means the change is as large as the original response. The two other-year columns reuse the same records.",
        "",
        "| File | Other exhibits | Catalog B | Familiar | Reworded |",
        "|---|---:|---:|---:|---:|",
        *(row(k, *(f"{data[k][s]:.4f}" for s in PANELS)) for k in guard.ARMS),
        "",
    ]
