"""Predict the opening decision from saved activations and actual GGUF factors."""

import sys
from pathlib import Path

import dense_station_fit as fit
from binding_portable import checksum
from width_study import read

c, trial, cases = fit.c, fit.trial, fit.cases


def marker(k):
    return fit.marker(k).parent / "forecast.json"


def config(k):
    return {
        "code": checksum(Path(__file__)),
        "weights": read(fit.marker(k))["digest"],
        "features": read(trial.capture().stage(k).marker(k))["digest"],
        "readout": checksum(Path(fit.spare.__file__)),
    }


def checked(k, path=None):
    data = c.load(path or marker(k), config(k))
    if set(data) != set(fit.RULES):
        raise ValueError("Missing forecast")
    for rows in data.values():
        if len(rows) != cases.HALF or any(
            type(v) != int or v not in (-1, 0, 1) for v in rows
        ):
            raise ValueError("Incomplete forecast")
    return data


def stats(predictions):
    truth = fit.probes.labels()[cases.HALF :]
    right = {
        i
        for i, (s, q) in enumerate(zip(predictions, truth, strict=True), cases.HALF)
        if s == q[-1]
    }
    return [
        predictions.count(1),
        len(right),
        len(cases.pairs(right, 1, True)),
        len(cases.pairs(right, 1, False)),
    ]


def forecast(k):
    import numpy as np

    import bit_tensors

    if marker(k).is_file():
        return checked(k)
    cfg = config(k)
    edits = fit.checked(k)["edits"]
    doc, width = trial.capture_record(k)
    stage = trial.capture().stage(k)
    _, (model, adapter) = stage.prior.pack.verify(k)
    gg = bit_tensors.library()
    weights = {v.name: v for v in gg.GGUFReader(str(model)).tensors}
    token = weights["token_embd.weight"]
    head = gg.dequantize(
        token.data.reshape(131072, -1)[doc["tokens"][:2]], token.tensor_type
    ).astype(float)
    head *= weights["output_norm.weight"].data.ravel()
    features = (
        np.fromfile(stage.trace(k), dtype="<f4")
        .reshape(trial.capture().N, -1)[: cases.N]
        .astype(float)
    )
    scale = np.sqrt(np.mean(features[:, width:] ** 2, axis=1) + 1e-5)
    x = features[:, :width] / scale[:, None]
    base = np.asarray(fit.base.margins(doc["records"][: cases.N]))
    a, b = fit.prior.A, fit.prior.B
    original = {v.name: v.data for v in gg.GGUFReader(str(adapter)).tensors}
    data = {}
    for arm, edit in edits.items():
        matrices = {
            v.name: v.data for v in gg.GGUFReader(str(fit.path(k, arm))).tensors
        }
        aa, bb = matrices[a].copy(), matrices[b].copy()
        delta = fit.spare.response(x, head, aa, bb, fit.spare.SLOTS)
        aa[fit.spare.SLOTS] = 0
        bb[:, fit.spare.SLOTS] = 0
        restored = {**matrices, a: aa, b: bb}
        if original.keys() != restored.keys() or any(
            not np.array_equal(original[key], v) for key, v in restored.items()
        ):
            raise ValueError("Unexpected adapter edit")
        margin = base + delta[:, 0] - delta[:, 1]
        signs = np.sign(margin).astype(int).tolist()
        train = fit.probes.labels()[: cases.HALF]
        if (
            not np.isfinite(margin).all()
            or sum(s == q[-1] for s, q in zip(signs[: cases.HALF], train, strict=True))
            != edit["right"]
        ):
            raise ValueError("Cannot reproduce fit")
        data[arm] = signs[cases.HALF :]
        print("Forecast", k, arm, stats(data[arm]), flush=True)
    c.save(marker(k), cfg, data, lambda p: checked(k, p))


def jobs():
    from campaign import Work

    for k in fit.FILES:
        yield Work(
            "station-forecast-" + k,
            marker(k),
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--station-forecast",
                k,
            ),
            (fit.marker(k),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        forecast(sys.argv[1])
