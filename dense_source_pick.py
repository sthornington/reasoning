"""Choose two candidate sites using training queries and three native digit keys."""

from pathlib import Path

import dense_source_tap as tap
from binding_portable import checksum
from width_study import read

data, c = tap.data, tap.c
DONE = data.ROOT / "selection.json"
COUNT = 2


def cfg():
    return {
        "program": checksum(Path(__file__)),
        "features": [read(tap.marker(k))["digest"] for k in tap.FILES],
        "inputs": read(data.READY)["digest"],
    }


def checked(path=DONE):
    import math

    doc = c.load(path, cfg())
    if len(doc) != COUNT or len({v[0] for v in doc}) != COUNT:
        raise ValueError("Expected two distinct layers")
    for l, h, delta, matched, base, opposite in doc:
        if (
            not (0 <= l < tap.L and 0 <= h < 32)
            or not all(0 <= x <= 1 for x in (matched, base, opposite))
            or not math.isclose(delta, matched - 0.5 * (base + opposite), abs_tol=1e-6)
        ):
            raise ValueError("Invalid candidate")
    return doc


def rank(wide, peak, keys, targets):
    import numpy as np

    n = len(targets)
    if (
        not n
        or n % 4
        or wide.shape != peak.shape
        or peak.shape != (n, tap.L, tap.Q)
        or keys.shape != (n, tap.L, 3, tap.K)
        or not np.isin(targets, [1, 2]).all()
    ):
        raise ValueError("Wrong head dimensions")
    targets = np.asarray(targets, dtype=int)
    if not np.array_equal(targets + targets[np.arange(n) ^ 2], np.full(n, 3)):
        raise ValueError("Unmatched donor")

    def score(queries):
        dot = np.einsum(
            "blgsh,bltgh->blgst",
            queries.reshape(n, tap.L, 8, 4, tap.D),
            keys.reshape(n, tap.L, 3, 8, tap.D),
        )
        dot = dot.reshape(n, tap.L, 32, 3) / np.sqrt(tap.D)
        probs = np.exp(dot - dot.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        return probs[np.arange(n), :, :, targets].mean(axis=0)

    matched, base, opposite = (score(v) for v in (wide, peak, wide[np.arange(n) ^ 2]))
    delta = matched - 0.5 * (base + opposite)
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite site ranking")
    selected = []
    for i in np.argsort(-delta.ravel(), kind="stable"):
        layer, head = divmod(int(i), 32)
        if all(layer != v[0] for v in selected):
            selected.append(
                [
                    layer,
                    head,
                    *(float(v[layer, head]) for v in (delta, matched, base, opposite)),
                ]
            )
            if len(selected) == COUNT:
                return selected
    raise ValueError("Insufficient query sites")


def run():
    import numpy as np

    if DONE.exists():
        return checked()
    frozen = cfg()
    histories = data.checked()[: data.HOLDOUT]
    keep = [i for i, v in enumerate(histories) if v[1] == "same"]
    if len(keep) != 128 or max(keep) >= data.HOLDOUT:
        raise ValueError("Wrong discovery block")

    def view(k):
        tap.checked(k)
        return np.memmap(
            tap.trace(k), mode="r", dtype="<f4", shape=(data.N, tap.L, tap.WIDTH)
        )[: data.HOLDOUT]

    peak, wide = (view(k) for k in tap.FILES)
    key = peak[keep, :, tap.Q : tap.Q + 3 * tap.K].reshape(len(keep), tap.L, 3, tap.K)
    sites = rank(
        wide[keep, :, : tap.Q],
        peak[keep, :, : tap.Q],
        key,
        [histories[i][4] for i in keep],
    )
    c.save(DONE, frozen, sites, checked)
    print("Selected two query heads", sites, flush=True)


def job():
    from campaign import Work

    return Work(
        "source-heads",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--source-heads"),
        tuple(tap.marker(k) for k in tap.FILES),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
