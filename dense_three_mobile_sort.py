"""Retrospective random coordinate controls. No selection on evaluation scores."""

from pathlib import Path
from statistics import median

import dense_three_mobile_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
READY = fit.ROOT / "random-seeds.json"
DRAWS = 128
TASKS = ("all", "four", "plain", "known negation", "recombined", "new root")
BOUNDS = (384, 96, 96, 96, 96, 96)


def config():
    return {
        "source": checksum(SCRIPT),
        "parent": checksum(fit.SCRIPT),
        "weights": read(fit.READY)["digest"],
        "count": DRAWS,
        "first": fit.SEED,
    }


def tally(signs):
    if len(signs) != fit.panel.TEST or set(signs) - {1, -1, 0}:
        raise ValueError("Wrong comparison shape")
    hits = [s == (1 if i % 4 < 2 else -1) for i, s in enumerate(signs)]
    return [
        sum(hits),
        sum(all(hits[i : i + 4]) for i in range(0, len(hits), 4)),
        *(sum(h for i, h in enumerate(hits) if i // 8 % 4 == k) for k in range(4)),
    ]


def run():
    import numpy as np

    if READY.is_file():
        return checked()
    spec = config()
    d = fit.checked()
    trains = []
    replay = isolated(fit)

    def record(x, positions, goals, labels):
        trains.append((x[:, 0], fit.axes(positions, goals)))
        return fit.learn(x, positions, goals, labels)

    replay.learn = record
    weights, doc = replay.compute()
    if (
        len(trains) != 1
        or d != {**doc, "files": d["files"]}
        or any(data != fit.head(fit.C, a).read_bytes() for a, data in weights.items())
    ):
        raise ValueError("Refit did not reproduce original deployment")
    x, y = trains[0]
    rows = fit.cap.checked()[fit.cap.TRAIN :]
    held = np.frombuffer(b"".join(r[-1] for r in rows), dtype="<f4").reshape(
        len(rows), 2, 5, 176
    )
    loc = np.array([r[0] for r in rows])
    draws = []
    indices = set()
    for seed in range(fit.SEED, fit.SEED + DRAWS):
        ids = np.sort(np.random.default_rng(seed).choice(176, 48, replace=False))
        indices.add(tuple(ids))
        tail = fit.encode(fit.RANDOM, fit.regress(x[:, :, ids], y), ids)
        pred = fit.predict(fit.RANDOM, held, tail, loc)
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite random scores")
        draws.append(tally(np.sign(pred).astype(int).tolist()))
    if len(indices) != DRAWS:
        raise ValueError("Repeated coordinates")
    fit.cap.STORE.save(READY, spec, draws, checked)
    print("Matched random sets", summary(), flush=True)


def checked(file=READY):
    rows = fit.cap.STORE.load(file, config())
    d = fit.checked()
    if (
        len(rows) != DRAWS
        or rows[0] != tally(d["signs"][fit.RANDOM][fit.cap.TRAIN :])
        or any(
            sum(r[2:]) != r[0]
            or 4 * r[1] > r[0]
            or any(
                type(t) != int or not 0 <= t <= n
                for t, n in zip(r, BOUNDS, strict=True)
            )
            for r in rows
        )
    ):
        raise ValueError("Changed random trials")
    return rows


def summary():
    controls = checked()
    selected = tally(fit.checked()["signs"][fit.SORTED][fit.cap.TRAIN :])
    return [
        (
            label,
            n,
            median(v),
            min(v),
            max(v),
            sum(z < n for z in v),
            sum(z == n for z in v),
            sum(z > n for z in v),
        )
        for label, n, v in zip(
            TASKS, selected, zip(*controls, strict=True), strict=True
        )
    ]


def job():
    from campaign import Work

    return Work(
        "mobile-random-sets",
        READY,
        ("flock", ".local/coupled-rows.lock", "./run-block-cut", "--mobile-sort"),
        (fit.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
