"""Test all date locators without changing weights when the date moves."""

import array
import sys
from pathlib import Path

import dense_three_subject_layout as panel
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
f = panel.f
d, cap = f.d, f.cap
ROOT = panel.ROOT / "observed"
capture = isolated(d.old)
capture.ROOT, capture.SCRIPT, capture.native = ROOT, SCRIPT, cap.runner.reader
capture.N, capture.STRIDE, capture.REPEATS = (
    panel.N,
    cap.SIZE,
    tuple(range(3, panel.N, 19)),
)
capture.inputs, capture.fit = panel.inputs, cap.stage.fit
source = capture.marker
check = capture.checked
ARMS = (f.BASE, *f.MAPS, f.SHIFT)


def marker(c):
    if c not in f.CUTS:
        raise ValueError("Unregistered size")
    return ROOT / (c + "-results.json")


def configuration(c):
    return {
        "script": checksum(SCRIPT),
        "baseline": cap.config(c),
        "labels": read(panel.READY)["digest"],
        "weights": read(f.marker(c))["digest"],
        "binary": capture.native.built(),
    }


def verified(c, file=None):
    path = check(c, file)
    with path.open("rb") as stream:
        for v in panel.inputs():
            n = len(v) - 2
            start = cap.old.SAMPLE.unpack(stream.read(cap.old.SAMPLE.size))
            cap.old.validate(start, n)
            values = array.array("f", stream.read(cap.SIZE - cap.old.SAMPLE.size))
            cap.validate(values, n, int(start[16]))
    return path


capture.config, capture.checked = configuration, verified


def config(c):
    f.checked(c)
    return {**configuration(c), "raw": read(source(c))["digest"]}


def changed_targets(original, shifted, y):
    import numpy as np

    if len(original) != len(shifted) or len(y) != len(original):
        raise ValueError("Unequal layouts")
    old = np.asarray(y)
    result = np.full(len(y), -1, dtype=int)
    for i in range(0, len(y), 8):
        j = i + 4
        start = old[j]
        if start < 0 or not np.all(old[j : i + 8] == start):
            raise ValueError("Inconsistent card position")
        date = original[j][start : start + 7]
        hits = [k for k in range(len(shifted[j])) if shifted[j][k : k + 7] == date]
        if len(date) != 7 or len(hits) != 1 or hits[0] <= start:
            raise ValueError("Ambiguous or unmoved label")
        x = hits[0]
        for k in range(j, i + 8):
            if original[k][start : start + 7] != date or shifted[k][x : x + 7] != date:
                raise ValueError("Changed date contents")
            result[k] = x
    return result


def comparisons(y, z, before, after):
    import numpy as np

    if not (y.shape == z.shape == before.shape == after.shape) or not np.array_equal(
        y >= 0, z >= 0
    ):
        raise ValueError("Unmatched predictions")
    rows = []
    for i in (0, d.HELD):
        idx = np.arange(i, i + d.HELD)
        idx = idx[y[idx] >= 0]
        if len(idx) != 192 or not (z[idx] > y[idx]).all():
            raise ValueError("Invalid layout controls")
        old = before[idx] == y[idx]
        new = after[idx] == z[idx]
        rows.append(
            [
                int(x.sum())
                for x in (
                    old,
                    new,
                    old & new,
                    ~old & new,
                    old & ~new,
                    after[idx] == y[idx],
                    new & ((idx & 2) == 0),
                    new & ((idx & 2) > 0),
                )
            ]
        )
    return rows


def checked(c, file=None):
    doc = f.STORE.load(file or marker(c), config(c))
    previous = f.checked(c)["locations"]
    if set(doc) != set(ARMS):
        raise ValueError("Unmatched arms")
    for a, rows in doc.items():
        for counts, ref in zip(rows, previous[a][1:], strict=True):
            f.prior.a.ensure_bounds(counts, [192] * 6 + [96, 96])
            old, new, both, gain, loss, stayed, mismatch, equal = counts
            if (
                old != ref[0]
                or old != both + loss
                or new != both + gain
                or new != mismatch + equal
                or new + stayed > 192
                or old + gain > 192
            ):
                raise ValueError("Inconsistent paired score")
    return doc


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    y = f.targets()[:, 0]
    y = np.concatenate((y[-d.HELD :], y[d.TRAIN : d.TRAIN + d.HELD]))
    old = panel.before()
    new = panel.checked()["prompts"]
    z = changed_targets(old, new, y)

    def rows(path, n):
        return np.fromfile(path, dtype="<f4", count=(cap.SIZE // 4) * n).reshape(n, -1)

    def predict(raw, seq):
        x = raw[:, 18:].reshape(panel.N, cap.LENGTH, 4)
        lens = np.array(list(map(len, seq)))
        out = {f.BASE: raw[:, 17].astype(int)}
        for a in f.MAPS:
            w = np.frombuffer(f.head(c, a).read_bytes()[-f.N * 4 :], dtype="<f4")
            out[a] = f.locate(x, lens, w)
        out[f.SHIFT] = (out[f.JOINT] + 1) % lens
        return out

    raw = rows(cap.checked(c), d.N)
    first = predict(
        np.concatenate((raw[-d.HELD :], raw[d.TRAIN : d.TRAIN + d.HELD])), old
    )
    second = predict(rows(verified(c), panel.N), new)
    out = {a: comparisons(y, z, first[a], second[a]) for a in ARMS}
    if cfg != config(c):
        raise ValueError("Changed controls")
    f.STORE.save(marker(c), cfg, out, lambda p: checked(c, p))
    print("Verified location transfer", c, out, flush=True)


def jobs(c):
    from campaign import Work

    yield Work(
        "subject-map-shift-" + c,
        source(c),
        (*cap.job(c).command[:-2], SCRIPT.name, c, "record"),
        (panel.READY, f.marker(c), cap.runner.reader.BUILD),
    )
    yield Work(
        "subject-map-assess-" + c,
        marker(c),
        (
            "flock",
            ".local/readapt.lock",
            "./run-block-cut",
            "--subject-shift",
            c,
            "assess",
        ),
        (source(c),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        cut, task = sys.argv[1:]
        if task == "record":
            ROOT.mkdir(parents=True, exist_ok=True)
            capture.run(cut)
        elif task == "assess":
            run(cut)
        else:
            raise ValueError("Unknown operation")
