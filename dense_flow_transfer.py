"""Compare all deployed corrections on one held set of actual compressed inputs."""

import math
from statistics import mean

import dense_flow_fit as fit
import dense_path_metrics as metrics
import dense_signal as signal
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

d, f = fit.d, fit.f
FILES = (d.PACKED, *d.ARMS[:2], *d.FLOW)
DONE = f.ROOT / "fixed-inputs.json"
STAGES = ("Gate and up", "Branch", "Outgoing")


def config(verify):
    cfg = {
        "version": 1,
        "parent": read(d.TRACED)["sha256"],
        "uniform": read(f.marker(d.PACKED))["sha256"],
        "fit": read(f.FIT)["digest"],
        "previous": read(f.t.edits.DONE)["digest"],
        "split": [512, 768],
    }
    if verify:
        d.traced()
        f.checked(d.PACKED)
        fit.records()
        for k in (d.ORIGINAL, *FILES):
            if checksum(f.t.model(k)) != f.t.info(k)["model"]:
                raise ValueError("Changed input file")
    return cfg


def project(gg, tables, i, x):
    import numpy as np

    import rule_vote_wait as w

    def matrix(role):
        return tables[f"blk.{i}.ffn_{role}.weight"]

    def apply(role, z):
        return d.bits.c.w.p.project(gg, matrix(role), z)

    norm = (w.f.normalize(x) * matrix("norm").data.ravel()).astype("f")
    gate, up = apply("gate", norm), apply("up", norm)
    branch = apply("down", (gate / (1 + np.exp(-np.clip(gate, -80, 80)))) * up)
    return (gate, up), (branch,), (x + branch,)


def energy(parts):
    return sum(signal.powers(x) for x in parts)


def compare(ref, out):
    result = []
    for want, got in zip(ref, out, strict=True):
        denom = energy(want)
        diff = energy([a - b for a, b in zip(want, got, strict=True)])
        if any(v <= 0 for v in denom):
            raise ValueError("Undefined reference")
        result.append((diff / denom).tolist())
    return result


def checked(file=DONE):
    doc = read(file)
    values = doc["data"]
    if (
        doc["config"] != config(False)
        or doc["digest"] != digest(values)
        or set(values) != set(FILES)
    ):
        raise ValueError("Changed prediction")
    for layers in values.values():
        if len(layers) != 26:
            raise ValueError("Incomplete layer set")
        for stages in layers:
            if len(stages) != len(STAGES) or any(
                len(g) != len(metrics.GPU_KINDS)
                or not all(0 <= x < math.inf for x in g)
                for g in stages
            ):
                raise ValueError("Invalid stage ratios")
    return values


def run():
    import bit_tensors

    if DONE.exists():
        checked()
        return
    cfg = config(True)
    gg = bit_tensors.library()
    readers = {
        k: {v.name: v for v in gg.GGUFReader(str(f.t.model(k))).tensors}
        for k in (d.ORIGINAL, *FILES)
    }
    parent, student = metrics.matrices(d.PACKED, True)
    data = {k: [] for k in FILES}
    for i in range(26):
        idx = slice(6144 * i, 6144 * i + 3072)
        target = project(gg, readers[d.ORIGINAL], i, parent[:, idx])
        for k in FILES:
            state = project(gg, readers[k], i, student[:, idx])
            data[k].append(compare(target, state))
        print("Checked layer", i + 1, flush=True)
    if config(True) != cfg:
        raise ValueError("Changed sources")
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified fixed-input transfers", flush=True)


def means(layers):
    return [
        [mean(items) for items in zip(*stage, strict=True)]
        for stage in zip(*layers, strict=True)
    ]


def report():
    if not DONE.is_file():
        return []
    data = checked()
    lines = [
        "### Does the correction help on the same unseen compressed inputs?",
        "",
        "We gave each edited branch the exact input that reached the unedited compressed model at that layer. The target is the organized parent on its own input. Only the 256 histories outside the fit enter this comparison. Each branch is replayed separately in floating point from decoded weights. The next layer never receives that replayed output.",
        "",
        "Gate and up pools the two linear projections. Branch includes the nonlinearity and down projection. Outgoing adds the incoming residual from the corresponding model. Each cell is the mean over 26 layers of squared error divided by parent energy for that group and stage. Lower is better. The four change columns use differences within pairs.",
        "",
        row("File", "Stage", *metrics.GPU_KINDS),
        "|---|---|" + "---:|" * 8,
    ]
    for k in FILES:
        for name, vals in zip(STAGES, means(data[k]), strict=True):
            lines.append(row(k, name, *(f"{x:.6f}" for x in vals)))
    return [*lines, ""]


if __name__ == "__main__":
    run()
