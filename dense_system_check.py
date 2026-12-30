"""Account for prefix bytes, topic dependence and the joint effect of two swaps."""

import math
from pathlib import Path

import dense_system_probe as d
from binding_portable import checksum
from width_study import read

s = d.s
DONE = d.ROOT / "dependence.json"
PARTS = ((s.KEYS, s.VALUES), (s.FIRST, s.REST))
MODES = (s.SELF, s.DONOR, *s.PARTS)


def topics():
    import work_preserve as w

    sources = w.f.lessons()
    names = list(dict.fromkeys(z[0]["name"] for z in sources))[8:]
    result = [names.index(z[0]["name"]) for z in sources if z[0]["name"] in names]
    if result != [0, 0, 1, 1, 2, 2, 3, 3]:
        raise ValueError("Unexpected repeated topics")
    return result


def config():
    return {
        "driver": checksum(Path(__file__)),
        "source": d.score_config(),
        "scores": read(d.SCORE)["digest"],
        "topics": topics(),
    }


def byte_counts(base, wide, sections):
    import numpy as np

    a, b = memoryview(base), memoryview(wide)
    aa, bb = list(s.split(a, sections)), list(s.split(b, sections))
    if aa != bb:
        raise ValueError("Different formats")
    result = {m: [0, 0] for m in (s.DONOR, *s.PARTS)}
    energy = {g: np.zeros((26, 2)) for g in (s.KEYS, s.VALUES)}
    for group, layer, lo, mid, hi in aa:
        if layer == 0 and a[lo:hi] != b[lo:hi]:
            raise ValueError("Unexpected edit before first feed-forward branch")
        for mode, start, end in ((s.FIRST, lo, mid), (s.REST, mid, hi)):
            changed = int(
                np.count_nonzero(
                    np.frombuffer(a[start:end], dtype="u1")
                    != np.frombuffer(b[start:end], dtype="u1")
                )
            )
            for m in (mode, group, s.DONOR):
                result[m][0] += end - start
                result[m][1] += changed
        x, y = (np.frombuffer(raw[lo:hi], dtype="<f2").astype("d") for raw in (a, b))
        energy[group][layer] += np.sum((x - y) ** 2), np.sum(y**2)
    if any(
        not np.isfinite(arr).all() or (arr[:, 1] <= 0).any() for arr in energy.values()
    ):
        raise ValueError("Bad state")
    if result[s.DONOR][1] != int(
        np.count_nonzero(np.frombuffer(a, dtype="u1") != np.frombuffer(b, dtype="u1"))
    ):
        raise ValueError("Unexpected change outside K/V")
    return {
        "bytes": result,
        "relative": {g: (arr[:, 0] / arr[:, 1]).tolist() for g, arr in energy.items()},
    }


def contrast(x, tools):
    if tools:
        return x[[0, 0, 3, 7]] - x[[2, 4, 6, 5]]
    return x[::2] - x[1::2]


def power(x):
    import numpy as np

    return np.einsum("ij,ij->i", x, x)


def pair_stats(ref, rec, tools):
    """For each pair (or eight tool histories), preserve its contribution to each numerator."""
    import numpy as np

    if len(ref) != 8 or rec.shape != ref.shape:
        raise ValueError("Incomplete group")
    dif = ref - rec
    h = power(dif).reshape(-1, 2).sum(1) / 2
    num = power(contrast(dif, tools))
    den = power(contrast(ref, tools))
    rows = np.stack((h, num, den), axis=1)
    return rows.sum(axis=0, keepdims=True) if tools else rows


def aggregate(rows, omit=None):
    import numpy as np

    if [len(z) for z in rows] != [32, 32, 32, 8]:
        raise ValueError("Mismatched groups")
    if omit is not None and not 0 <= omit < 36:
        raise ValueError("Out of range")
    scores = []
    for j, arr in enumerate(rows):
        if omit is not None:
            if j < 3 and omit < 32:
                arr = np.delete(arr, omit, axis=0)
            if j == 3 and omit >= 32:
                arr = np.delete(arr, [2 * (omit - 32), 2 * (omit - 32) + 1], axis=0)
        h, num, den = arr.sum(axis=0)
        if den <= 0:
            raise ValueError("No reference energy")
        scores.append((h / (len(arr) * (8 if j == 3 else 2)), num / den))
    return np.asarray(scores)


def joint(entries):
    """Squared errors for predicting a measured joint shift by zero, A, B or A + B."""
    a, z, x, y = entries
    return [float(power(v).sum()) for v in (z - a, z - x, z - y, (z - x) - (y - a))]


def analyze(ref, arms, scores):
    import numpy as np

    rows = {m: [[] for _ in d.STAGES] for m in (s.SELF, s.DONOR)}
    sums = np.zeros((2, 2, 4), dtype="d")
    for start in range(0, 256, 8):
        j = start // 64
        key = slice(start, start + 8)
        parent = d.roots(ref[key])
        states = {m: d.roots(arms[m][key]) for m in MODES}
        for m in rows:
            rows[m][j].append(pair_stats(parent, states[m], j == 3))
        for i, (x, y) in enumerate(PARTS):
            entries = [states[m] for m in (s.SELF, s.DONOR, x, y)]
            sums[i, 0] += joint(entries)
            sums[i, 1] += joint([contrast(a, j == 3) for a in entries])
    for m, parts in rows.items():
        rows[m] = [np.vstack(part) for part in parts]
        if not np.allclose(
            aggregate(rows[m]), np.asarray(scores[m])[:, :2], rtol=1e-10, atol=1e-13
        ):
            raise ValueError("Disagrees with the registered score")
    diff = np.asarray(
        [
            (aggregate(rows[s.DONOR], k) - aggregate(rows[s.SELF], k)).mean(0)
            for k in range(36)
        ]
    )
    if (sums[:, :, 0] <= 0).any():
        raise ValueError("No joint change")
    return {
        "ranges": np.stack([diff.min(0), diff.max(0)], axis=1).tolist(),
        "wins": int((diff < 0).all(1).sum()),
        "ratios": (sums[:, :, 1:] / sums[:, :, :1]).tolist(),
    }


def checked(file=DONE):
    doc = s.c.load(file, config())
    if set(doc) != set(s.LAYOUTS[1:]):
        raise ValueError("Missing layouts")
    for info in doc.values():
        totals = info["bytes"]
        if set(totals) != set(MODES[1:]) or any(
            not 0 <= changed <= n for n, changed in totals.values()
        ):
            raise ValueError("Impossible byte count")
        for a, b in PARTS:
            if [x + y for x, y in zip(totals[a], totals[b], strict=True)] != totals[
                s.DONOR
            ]:
                raise ValueError("Incomplete coverage")
        if set(info["relative"]) != {s.KEYS, s.VALUES} or any(
            len(vals) != 26 or vals[0] != 0 or any(not 0 <= z < math.inf for z in vals)
            for vals in info["relative"].values()
        ):
            raise ValueError("Invalid layer comparison")
        if (
            len(info["ranges"]) != 2
            or any(not -math.inf < a <= z < math.inf for a, z in info["ranges"])
            or not 0 <= info["wins"] <= 36
        ):
            raise ValueError("Bad interval")
        if len(info["ratios"]) != 2 or any(
            len(items) != 2
            or any(len(v) != 3 or any(not 0 <= x < math.inf for x in v) for v in items)
            for items in info["ratios"]
        ):
            raise ValueError("Incorrect ratios")
    return doc


def run():
    import numpy as np

    if DONE.exists():
        return checked()
    cfg = config()
    scores = d.scores()

    def mem(k, m):
        return np.memmap(d.path(k, m), mode="r", dtype="<f4", shape=d.COUNTS)

    d.checked(s.WIDE, deep=True)
    parent = mem(s.WIDE, s.SELF)
    wide = s.state(s.WIDE, s.SELF).read_bytes()
    if (
        s.checksum(s.state(s.WIDE, s.SELF))
        != read(s.marker(s.WIDE))["data"]["states"][s.SELF]
    ):
        raise ValueError("Changed donor")
    output = {}
    for k in s.LAYOUTS[1:]:
        d.checked(k, deep=True)
        s.checked(k)
        counts = byte_counts(s.state(k, s.SELF).read_bytes(), wide, s.cases()[0])
        measures = analyze(parent, {m: mem(k, m) for m in MODES}, scores[k])
        output[k] = {**counts, **measures}
        print("Verified omissions", k, measures["wins"], flush=True)
    if cfg != config():
        raise ValueError("Measurements changed")
    s.c.save(DONE, cfg, output, checked)


def job():
    from campaign import Work

    return Work(
        "system-probe-check", DONE, ("./torch-run", "dense_system_check.py"), (d.SCORE,)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
