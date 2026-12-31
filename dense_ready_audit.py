"""Independently predict deployed scores including the cost of the displaced channels."""

import sys
from pathlib import Path

import dense_ready_fit as fit
import dense_station_forecast as forecast
from binding_portable import checksum
from width_study import read

cap, cases, c = fit.cap, fit.cases, fit.c


def marker(k):
    return fit.marker(k).parent / "forecast.json"


def config(k):
    return {
        "code": checksum(Path(__file__)),
        "fit": read(fit.marker(k))["digest"],
        "features": read(fit.trial.capture().stage(k).marker(k))["digest"],
        "split": read(cases.READY)["digest"],
        "probes": checksum(Path(fit.old.probes.__file__)),
    }


def checked(k, path=None):
    doc = c.load(path or marker(k), config(k))
    if (
        set(doc["out"]) != set(fit.RULES)
        or not 0 <= doc["open"] <= cases.HALF
        or len(doc["pilot"]) != 3
        or not all(0 <= q <= cases.HALF for q in doc["pilot"])
    ):
        raise ValueError("Missing readout")
    for v in doc["out"].values():
        if len(v) != cases.HALF or any(
            type(x) != int or x not in (-1, 0, 1) for x in v
        ):
            raise ValueError("Invalid score forecasts")
    return doc


def leave_out(state, labels):
    import numpy as np

    if len(state) != cases.HALF or len(labels) != len(state):
        raise ValueError("Only training stations allowed")
    idx = np.arange(cases.HALF) // 32
    scores = np.zeros_like(labels, dtype=float)
    for i in range(12):
        scores[idx == i] = fit.old.probes.fit(state, labels, idx != i, idx == i)
    left, right, choose, step, question, direct = scores.T
    return [
        int((score * labels[:, -1] > 0).sum())
        for score in (
            direct,
            step * question,
            np.where(choose > 0, left, right) * question,
        )
    ]


def run(k):
    import numpy as np

    import bit_tensors

    if marker(k).is_file():
        return checked(k)
    cfg = config(k)
    doc = fit.checked(k)
    selected = doc["indices"]
    gg = bit_tensors.library()
    original, width = fit.trial.capture_record(k)
    stage = fit.trial.capture().stage(k)
    _, (model, adapter) = stage.prior.pack.verify(k)

    def load(p):
        return {v.name: v for v in gg.GGUFReader(str(p)).tensors}

    base = load(model)
    fresh = load(fit.model(k))
    old = {name: v.data for name, v in load(adapter).items()}
    prefix = "blk.25.ffn_"
    down = fit.unpack(gg, base[prefix + "down.weight"])
    data = np.fromfile(
        stage.trace(k), dtype="<f4", count=cases.N * (width + fit.DIM)
    ).reshape(cases.N, -1)
    z, r = data[:, :width].copy(), data[:, width:].copy()
    state = fit.reconstruct(gg, k, z, r, down, old, len(z))
    labels = np.array(fit.old.probes.labels()[: cases.HALF])
    pilot = leave_out(state[: cases.HALF], labels)
    pre = state * fresh[prefix + "norm.weight"].data.ravel()
    gate, up = (
        pre @ fit.unpack(gg, fresh[prefix + name + ".weight"])[selected].T
        for name in ("gate", "up")
    )
    incoming = fit.silu(gate) * up
    a, b = fit.prior.A, fit.prior.B

    def projection(mats):
        return (
            mats[b].astype(float)
            @ mats[a].astype(float)[:, selected]
            * (8 / len(mats[a]))
        )

    before = down[:, selected] + projection(old)
    new = fit.unpack(gg, fresh[prefix + "down.weight"])[:, selected]
    token = base["token_embd.weight"]
    head = gg.dequantize(
        token.data.reshape(131072, -1)[original["tokens"][:2]], token.tensor_type
    ).astype(float)
    head *= base["output_norm.weight"].data.ravel()
    readout = head[0] - head[1]
    start = np.array(fit.old.base.margins(original["records"][: cases.N]))
    scale = fit.rms(r).ravel()
    without = start - (z[:, selected] @ (readout @ before)) / scale
    out = {}
    for arm in fit.RULES:
        current = {name: v.data for name, v in load(fit.path(k, arm)).items()}
        mask = np.ones(width, dtype=bool)
        mask[selected] = False
        if (
            set(current) != set(old)
            or any(
                not np.array_equal(old[key], current[key])
                for key in old
                if key not in (a, b)
            )
            or not np.array_equal(old[a][:, mask], current[a][:, mask])
        ):
            raise ValueError("Unexpected edits outside intervention")
        if not np.array_equal(
            old[b][:, : fit.SLOTS.start], current[b][:, : fit.SLOTS.start]
        ) or not np.array_equal(
            old[b][:, fit.SLOTS.stop :], current[b][:, fit.SLOTS.stop :]
        ):
            raise ValueError("Unexpected readout direction")
        delta = incoming @ (readout @ (new + projection(current))) / scale
        if arm == fit.OFF and np.any(delta):
            raise ValueError("Silenced channels affect readout")
        right = int(((start + delta)[: cases.HALF] * labels[:, -1] > 0).sum())
        if right != doc["edits"][arm]["fit"]:
            raise ValueError("Cannot reproduce fitting estimate")
        out[arm] = np.sign((without + delta)[cases.HALF :]).astype(int).tolist()
        print(k, arm, forecast.stats(out[arm]), flush=True)
    result = {
        "pilot": pilot,
        "open": int((gate[cases.HALF :, 2] > 0).sum()),
        "out": out,
    }
    c.save(marker(k), cfg, result, lambda p: checked(k, p))


def jobs():
    from campaign import Work

    for w, k in zip(fit.jobs(), fit.FILES, strict=True):
        yield Work(
            "ready-audit-" + k,
            marker(k),
            (*w.command[:-2], "--ready-audit", k),
            (w.marker,),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
