"""Locate a cutoff writer by varying only the question's final digit."""

import math
from pathlib import Path

import dense_source_tap as tap
from binding_portable import checksum
from width_study import read

data, c, PEAK = tap.data, tap.c, tap.PEAK
ROOT = data.ROOT / "cutoff"
DONE = ROOT / "ranking.json"
ARMS = ("positive", "neutral", "negative")


def cfg():
    return {
        "study": checksum(Path(__file__)),
        "original": read(tap.marker(PEAK))["digest"],
        "inputs": read(data.READY)["digest"],
        "system": tap.setup(PEAK)[0],
    }


def choose(ranks):
    if (
        len(ranks) != tap.L
        or any(len(layer) != 32 for layer in ranks)
        or not all(math.isfinite(score) for layer in ranks for score in layer)
    ):
        raise ValueError("Wrong number of sites or nonfinite values")
    sites = [[i, j, x] for i, scores in enumerate(ranks) for j, x in enumerate(scores)]
    plus = max(sites, key=lambda v: v[2])
    minus = min(sites, key=lambda v: v[2])
    nearby = min((s for s in sites if s[0] == plus[0]), key=lambda v: abs(v[2]))
    selection = [plus, nearby, minus]
    if len({tuple(s[:2]) for s in selection}) != 3 or not plus[2] > 0 > minus[2]:
        raise ValueError("Unusable contrasts")
    return selection


def checked(path=DONE):
    doc = c.load(path, cfg())
    selected = choose(doc["ranks"])
    if doc["chosen"] != selected:
        raise ValueError("Changed sites")
    return dict(zip(ARMS, selected, strict=True))


def scores(output, projection, cuts, others):
    import numpy as np

    n = len(cuts)
    if (
        output.shape != (n, tap.Q)
        or projection.shape != (10, tap.Q)
        or n != len(others)
        or n == 0
        or np.any(cuts == others)
        or not np.isin(cuts, range(10)).all()
        or not np.isin(others, range(10)).all()
    ):
        raise ValueError("Invalid cutoff pairs")
    product = (projection[cuts] - projection[others]) * output
    return product.reshape(n, 32, tap.D).sum(axis=2, dtype="d").mean(axis=0).tolist()


def run():
    import numpy as np

    import bit_tensors

    if DONE.is_file():
        return checked()
    spec = cfg()
    tap.checked(PEAK)
    histories = data.checked()[: data.HOLDOUT]
    keep = [i for i, x in enumerate(histories) if x[1] == "same"]
    if len(keep) != 128 or any(i ^ 4 not in keep for i in keep):
        raise ValueError("Incomplete discovery")
    cuts, others = (
        np.array([histories[i ^ b][5][0] % 10 for i in keep]) for b in (0, 4)
    )
    _, (p, a) = tap.setup(PEAK)
    gg = bit_tensors.library()
    w = {t.name: t for t in gg.GGUFReader(str(p)).tensors}
    if "output.weight" in w or any(
        "ffn_down.weight.lora_" not in t.name for t in gg.GGUFReader(str(a)).tensors
    ):
        raise ValueError("Incompatible readout")
    embed = w["token_embd.weight"]
    digits = gg.dequantize(
        embed.data.reshape(131072, -1)[list(data.DIGITS)], embed.tensor_type
    ).astype("d")
    digits *= w["output_norm.weight"].data.ravel()
    traces = np.memmap(
        tap.trace(PEAK), mode="r", dtype="<f4", shape=(data.N, tap.L, tap.WIDTH)
    )
    ranks = []
    for layer in range(tap.L):
        tensor = w[f"blk.{layer}.attn_output.weight"]
        matrix = gg.dequantize(tensor.data.reshape(3072, -1), tensor.tensor_type)
        if matrix.shape != (3072, tap.Q):
            raise ValueError("Unexpected attention shape")
        ranks.append(
            scores(traces[keep, layer, -tap.Q :], digits @ matrix, cuts, others)
        )
    sites = choose(ranks)
    ROOT.mkdir(parents=True, exist_ok=True)
    c.save(DONE, spec, {"ranks": ranks, "chosen": sites}, checked)
    print("Selected cutoff sites", sites, flush=True)


def job():
    from campaign import Work

    return Work(
        "cutoff-rank",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--cutoff-rank"),
        (tap.marker(PEAK),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
