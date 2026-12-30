"""Separate the input and weight effects on all 26 native branch responses."""

import math
import sys
from pathlib import Path

import dense_tile_input as i
from binding_portable import checksum
from width_study import read

b, d, c = i.b, i.d, i.c
ORDER = ("weight", "weight_on_small", "input", "input_on_small", "interaction", "total")


def marker(k):
    if k not in i.SMALL:
        raise ValueError("Wrong model")
    return i.ROOT / (k + ".json")


def config(k):
    marker(k)
    return {
        "program": checksum(Path(__file__)),
        "loss": checksum(Path(b.f.__file__)),
        "native": i.setup(),
        "crosses": {
            arm: read(i.marker(k + "-" + arm))["digest"]
            for arm in ("weights", "states")
        },
    }


def checked(k, file=None):
    rows = c.load(file or marker(k), config(k))
    if len(rows) != 26:
        raise ValueError("Incomplete response measurements")
    for record in rows:
        if set(record) != set(ORDER) or any(
            len(z) != 2 or any(not 0 <= n < math.inf for n in z)
            for z in record.values()
        ):
            raise ValueError("Missing branch measurement")
    zero = rows[0]
    if (
        zero["weight"] != zero["weight_on_small"]
        or zero["total"] != zero["weight"]
        or any(any(zero[z]) for z in ("input", "input_on_small", "interaction"))
    ):
        raise ValueError("Expected identical inputs at layer zero")
    return rows


def decompose(wide, weights, states, small):
    """Corner order is WW, CW, WC, CC with weights first and inputs second."""
    import numpy as np

    if not all(
        x.shape == wide.shape and np.isfinite(x).all()
        for x in (wide, weights, states, small)
    ):
        raise ValueError("Mismatched native activations")
    w = weights - wide
    s = states - wide
    interaction = small - states - w
    total = small - wide
    if not np.allclose(w + s + interaction, total, rtol=1e-10, atol=1e-12):
        raise ValueError("Branch contributions did not close")
    return dict(
        zip(
            ORDER,
            (w, small - states, s, small - weights, interaction, total),
            strict=True,
        )
    )


def native(path):
    import numpy as np

    raw = np.memmap(
        path.with_suffix(".bin"), mode="r", dtype="f", shape=(256, i.STRIDE // 4)
    )
    return raw[:, : 52 * 3072].reshape(256, 26, 2, 3072)


def run(k):
    import numpy as np

    dest = marker(k)
    if dest.exists():
        return checked(k)
    cfg = config(k)
    d.checked(k)
    d.checked(d.WIDE)
    for key in (k + "-weights", k + "-states"):
        i.checked(key)
    sources = list(
        map(
            native,
            (
                d.marker(d.WIDE),
                i.marker(k + "-weights"),
                i.marker(k + "-states"),
                d.marker(k),
            ),
        )
    )
    rows = []
    for j in range(26):
        wide, weights, states, small = [x[:, j].astype("d") for x in sources]
        if not (
            np.array_equal(wide[:, 0], weights[:, 0])
            and np.array_equal(small[:, 0], states[:, 0])
        ):
            raise ValueError("Mismatched intervention inputs")
        branches = [x[:, 1] - x[:, 0] for x in (wide, weights, states, small)]
        terms = decompose(*branches)
        vals = {key: b.f.losses(branches[0], diff) for key, diff in terms.items()}
        rows.append(vals)
    c.save(dest, cfg, rows, lambda p: checked(k, p))
    print("Verified native responses", k, rows[-1], flush=True)


def job(k):
    from campaign import Work

    return Work(
        "tiles-response-" + k,
        marker(k),
        ("./torch-run", "dense_tile_response.py", k),
        tuple(i.marker(k + "-" + arm) for arm in ("weights", "states")),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
