"""Test the direction of digit-specific head contributions one history at a time."""

import math
import sys
from pathlib import Path

import dense_cutoff_report as summary
from binding_portable import checksum
from followups import row
from width_study import read

rank, trial, fresh = summary.rank, summary.trial, summary.fresh
m = summary.m
START = "**Can the direct projection predict the direction on individual histories?**"


def source(panel):
    return {"original": trial.tap, "new": fresh.tap}[panel]


def marker(panel):
    return source(panel).data.ROOT / "direction.json"


def config(panel):
    study = source(panel)
    return {
        "program": checksum(Path(__file__)),
        "model": study.setup(study.PEAK)[0],
        "sites": read(rank.DONE)["digest"],
        "features": read(study.marker(study.PEAK))["digest"],
        "panel": panel,
    }


def checked(panel, path=None):
    rec = trial.c.load(path or marker(panel), config(panel))
    if set(rec) != set(rank.ARMS) or any(
        len(v) != 256 or not all(map(math.isfinite, v)) for v in rec.values()
    ):
        raise ValueError("Invalid contrasts")
    return rec


def contribution(states, wanted, cut, projection):
    import numpy as np

    if (
        projection.shape != (10, 128)
        or states.shape != (len(wanted), 128)
        or wanted.shape != cut.shape
        or wanted.shape != (len(states),)
        or not np.isin(wanted, range(10)).all()
        or not np.isin(cut, range(10)).all()
        or np.any(wanted == cut)
    ):
        raise ValueError("Bad digit pair")
    values = ((projection[wanted] - projection[cut]) * states).sum(axis=1, dtype="d")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite projection")
    return values.tolist()


def run(panel):
    import numpy as np

    import bit_tensors

    if marker(panel).exists():
        return checked(panel)
    study = source(panel)
    k = study.PEAK
    cfg = config(panel)
    sites = rank.checked()
    if any(l != 25 for l, h, s in sites.values()):
        raise ValueError("Different layer selected")
    study.checked(k)
    xs = study.data.checked()
    ids = m.group(xs, 0, "same") + m.group(xs, 1, "same")
    wanted = np.array([xs[i][5][xs[i][4]] % 10 for i in ids])
    cut = np.array([xs[i][5][0] % 10 for i in ids])
    _, (p, a) = study.setup(k)
    gg = bit_tensors.library()
    weights = {x.name: x for x in gg.GGUFReader(str(p)).tensors}
    if "output.weight" in weights or any(
        "ffn_down.weight.lora_" not in t.name for t in gg.GGUFReader(str(a)).tensors
    ):
        raise ValueError("Wrong adapter or readout")
    emb = weights["token_embd.weight"]
    digits = gg.dequantize(
        emb.data.reshape(131072, -1)[list(study.data.DIGITS)], emb.tensor_type
    ).astype("d")
    digits *= weights["output_norm.weight"].data.ravel()
    block = weights["blk.25.attn_output.weight"]
    readout = digits @ gg.dequantize(block.data.reshape(3072, -1), block.tensor_type)
    traces = np.memmap(
        study.trace(k),
        mode="r",
        dtype="<f4",
        shape=(study.data.N, study.L, study.WIDTH),
    )
    results = {}
    for arm, (layer, h, _) in sites.items():
        start = study.WIDTH - study.Q + h * study.D
        results[arm] = contribution(
            traces[ids, layer, start : start + study.D],
            wanted,
            cut,
            readout[:, h * study.D : (h + 1) * study.D],
        )
    trial.c.save(marker(panel), cfg, results, lambda p: checked(panel, p))
    print("Verified direct contrasts", panel, flush=True)


def compare(pred, values, ids):
    if len(pred) != len(ids) or not ids:
        raise ValueError("Incomplete panel")
    obs = [
        (
            float(b),
            values["zero"][i][3] - values["unchanged"][i][3],
            values["double"][i][3] - values["unchanged"][i][3],
        )
        for i, b in zip(ids, pred, strict=True)
    ]
    stations = [
        sum(p for i, p in zip(ids, pred, strict=True) if i // 24 == j)
        for j in sorted({i // 24 for i in ids})
    ]
    return [
        sum(p > 0 for p in pred),
        sum(p < 0 for p in pred),
        sum(v > 0 for v in stations),
        sum(v < 0 for v in stations),
        sum(p * z < 0 for p, z, d in obs),
        sum(p * d > 0 for p, z, d in obs),
        sum(z * d > 0 for p, z, d in obs),
    ]


def panel_scores(panel):
    if not marker(panel).is_file():
        return {}
    inputs, actual = summary.outputs(panel)
    scores = checked(panel)
    return {
        arm: [
            compare(
                scores[arm][128 * j : 128 * (j + 1)],
                actual[arm],
                m.group(inputs, j, "same"),
            )
            for j in (0, 1)
        ]
        for arm in rank.ARMS
        if arm in actual
    }


def report():
    results = {k: panel_scores(k) for k in summary.LABELS}
    if not any(results.values()):
        return []
    rows = []
    for panel, scores in results.items():
        for arm, pairs in scores.items():
            for j, values in enumerate(pairs):
                rows.append(
                    row(
                        panel,
                        arm,
                        j + 1,
                        *values,
                        "yes" if min(values[4:6]) >= 96 else "no",
                    )
                )
    return [
        START
        + " [Predict changes in the correct reading’s lead over the cutoff](ACTIVATIONS.md#does-an-average-hide-an-effect-that-changes-with-the-example) on same-side histories using the known answer. Positive and Negative count predicted direct contributions by history. Up and Down count station means. Zero and Double count correct sign predictions out of 128. Same counts changes in the same direction under both interventions. Pass requires at least 96 correct signs for each intervention within a set. A head must pass every set on both panels. The predictions use answer labels and are only a diagnostic.",
        "",
        "| Panel | Site | Set | Positive | Negative | Up | Down | Zero | Double | Same | Pass |",
        "|---|---|" + "---:|" * 8 + "---|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    for label in summary.LABELS:
        study = source(label)
        yield Work(
            "cutoff-direction-" + label,
            marker(label),
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--cutoff-direction",
                label,
            ),
            (rank.DONE, study.marker(study.PEAK)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
