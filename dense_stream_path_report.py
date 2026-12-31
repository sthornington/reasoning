"""Compare narrow native residuals against the same retained parent coordinates."""

import math
import sys
from pathlib import Path
from statistics import fmean

import dense_stream_path as path
from binding_portable import checksum
from followups import row
from width_study import read

fold = path.fold
r, p, c = fold.recon, path.p, path.c
BASE = path.trials.BEFORE
START = "**Does an isolated improvement survive the earlier layers?**"


def marker(k):
    if k not in fold.LAYOUTS:
        raise ValueError("Unknown capture")
    return path.ROOT / (k + "-scores.json")


def config(k):
    return {
        "driver": checksum(Path(__file__)),
        "tap": path.settings(),
        "cut": k,
        "weights": read(p.DONE)["digest"],
        "layout": checksum(Path(p.__file__)),
        "metric": r.cfg(),
        "inputs": {a: read(path.marker(k, a))["digest"] for a in path.ORDER},
    }


def paths(k):
    import numpy as np

    raw = np.memmap(
        c.BINARY, mode="r", dtype="<f4", shape=(path.N, c.trace.STRIDE // 4)
    )
    return raw, {
        arm: np.memmap(
            path.marker(k, arm).with_suffix(".bin"),
            mode="r",
            dtype="<f4",
            shape=(path.N, path.STRIDE // 4),
        )
        for arm in path.ORDER
    }


def metrics(parent, cut, current):
    # The change needed to bring the cut to the surviving parent coordinates.
    return r.recovered(parent - cut, current - cut)


def decision(summary, matches):
    others = (BASE, r.STATE, r.SHAM)
    return [
        all(
            summary[r.TRUE][read][j] > max(summary[m][read][j] for m in others)
            for j in range(4, 8)
        )
        for read in (0, 1)
    ] + [matches[r.TRUE] > max(matches[m] for m in others)]


def summarize(data):
    scores = data["scores"]
    matches = data["matches"]
    if set(scores) != set(path.ORDER) or set(matches) != set(path.ORDER):
        raise ValueError("Missing native trajectories")
    result = {}
    for arm, rows in scores.items():
        if (
            len(rows) != 53
            or matches[arm] not in range(257)
            or any(
                len(v) != 8 or not all(math.isfinite(q) and q <= 1 for q in v)
                for v in rows
            )
        ):
            raise ValueError("Incomplete native comparison")
        if arm in (BASE, fold.ZERO, path.trials.RESTORE) and (
            any(any(v) for v in rows) or matches[arm] != matches[BASE]
        ):
            raise ValueError("Failed native replay")
        result[arm] = [[fmean(v[i] for v in rows[:52]) for i in range(8)], rows[52]]
    return result, decision(result, matches)


def checked(k, file=None):
    data = c.load(file or marker(k), config(k))
    if data["pass"] != summarize(data)[1]:
        raise ValueError("Selection changed")
    return data


def measure(k):
    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    c.checked()
    matches = {a: path.checked(k, a)["matched"] for a in path.ORDER}
    raw, models = paths(k)
    scores = {arm: [] for arm in path.ORDER}
    for i in range(53):
        x = raw[-path.CHECK :, i * p.FULL : (i + 1) * p.FULL].astype(float)
        parent = p.keep(x, 1, p.EXPECTED[k])
        xs = {
            key: v[-path.CHECK :, i * p.WIDTH : (i + 1) * p.WIDTH].astype(float)
            for key, v in models.items()
        }
        for arm, v in xs.items():
            scores[arm].append(metrics(parent, xs[BASE], v))
    data = {"scores": scores, "matches": matches}
    data["pass"] = summarize(data)[1]
    c.save(marker(k), cfg, data, lambda tmp: checked(k, tmp))
    print("Verified native trajectories", k, data["pass"], flush=True)


def report():
    rows, checks = [], []
    for k in fold.LAYOUTS:
        if not marker(k).is_file():
            continue
        data = checked(k)
        table, results = summarize(data)
        group = p.EXPECTED[k]
        for arm in path.ORDER:
            for label, values in zip(("mean", "final"), table[arm], strict=True):
                rows.append(
                    row(
                        group,
                        arm,
                        label,
                        data["matches"][arm],
                        *(f"{100 * q:.2f}" for q in values),
                    )
                )
        checks.append(row(group, *("yes" if ok else "no" for ok in results)))
    if not rows:
        return []
    return [
        START
        + " [Native paths on 256 familiar histories](ACTIVATIONS.md#what-changes-when-every-earlier-layer-also-runs-narrow). Report percent of squared error removed relative to the unmodified cut on the coordinates retained from the parent. Mean averages 52 boundaries. Final uses the normalized read into the tied output table. Match counts identical vocabulary winners out of 256. The same count appears in both rows. The reference model can be wrong.",
        "",
        "| Group | Fit | Site | Match | Prompt | Half | End | Tool | Prompt change | Half change | End change | Tool change |",
        "|---:|---|---|" + "---:|" * 9,
        *rows,
        "",
        "A pass requires the paired edit to beat the cut and both learned controls. Mean and final each require all four change groups.",
        "",
        "| Group | Mean | Final | Match |",
        "|---:|---|---|---|",
        *checks,
        "",
    ]


def jobs():
    from campaign import Work

    yield from path.jobs()
    for k in fold.LAYOUTS:
        yield Work(
            "stream-path-score-" + k,
            marker(k),
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--stream-path-score",
                k,
            ),
            tuple(path.marker(k, m) for m in path.ORDER),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        measure(sys.argv[1])
