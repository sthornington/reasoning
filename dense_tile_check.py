"""Replay every reloaded down projection on fixed activations outside the fit."""

import math
from pathlib import Path

import dense_tile_pack as b
from binding_portable import checksum
from skills_probe import digest
from width_study import read

m, p, c, f = b.m, b.p, b.c, b.f
DONE = b.ROOT / "projections.json"
ORDER = (b.BASE, *m.ARMS)


def config():
    return {
        "driver": checksum(Path(__file__)),
        "source": b.config(),
        "files": read(b.DONE)["digest"],
        "partition": [512, 768],
    }


def checked(file=DONE):
    rows = c.load(file, config())
    if len(rows) != 26:
        raise ValueError("Missing projections")
    for layer in rows:
        if set(layer) != set(ORDER):
            raise ValueError("Missing control")
        for arm, scores in layer.items():
            if len(scores) != 3 or any(
                len(pair) != 2 or not all(math.isfinite(x) and x >= 0 for x in pair)
                for pair in scores
            ):
                raise ValueError("Invalid errors")
            if arm == b.BASE and (scores[0] != scores[1] or scores[2] != [0, 0]):
                raise ValueError("Local changed before rounding")
    return rows


def effects(x, w, actual, selected):
    import numpy as np

    if (
        len(x) != 256
        or x.shape[1] != w.shape[1]
        or actual.shape != (len(w), len(selected))
        or len(set(selected)) != len(selected)
        or min(selected) < 0
        or max(selected) >= x.shape[1]
    ):
        raise ValueError("Inconsistent columns")
    keep = np.ascontiguousarray(x[:, selected])
    original = np.ascontiguousarray(w[:, selected])
    before = keep @ original.T
    after = keep @ actual.T
    return before, after


def measure(gg, layer, x, parent, files, record):
    import numpy as np

    key = f"blk.{layer}.ffn_down.weight"
    w = b.decode(gg, parent[key])
    goal = x @ w.T
    scores = {}
    for arm in ORDER:
        selected = m.columns(record[arm] if arm == b.BASE else record[arm]["units"])
        actual = b.decode(gg, files[arm][key])
        if arm == b.BASE and not np.array_equal(w[:, selected], actual):
            raise ValueError("Local reference changed")
        before, after = effects(x, w, actual, selected)
        scores[arm] = [
            f.losses(goal, error)
            for error in (goal - before, goal - after, after - before)
        ]
        del actual
    return scores


def run():
    import numpy as np

    import bit_tensors

    if DONE.exists():
        return checked()
    cfg = config()
    data = b.files(verify=True)
    p.native.checked()
    c.verify_source()
    gg = bit_tensors.library()

    def tables(path):
        return {t.name: t for t in b.reader(gg, path).tensors}

    parent = tables(c.BASE)
    tables_by_arm = {arm: tables(b.path(arm)) for arm in ORDER}
    _, states = p.measurements()
    results = []
    for j, plan in enumerate(data["layers"]):
        x = np.ascontiguousarray(states[512:, j])
        scores = measure(gg, j, x, parent, tables_by_arm, plan)
        results.append(scores)
        print(
            "Held projection", j, [round(scores[k][1][1], 6) for k in ORDER], flush=True
        )
    if cfg != config() or digest(data) != cfg["files"]:
        raise ValueError("Changed deployment")
    c.save(DONE, cfg, results, checked)


def job():
    from campaign import Work

    return Work("tiles-check", DONE, ("./torch-run", "dense_tile_check.py"), (b.DONE,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
