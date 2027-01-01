"""Separate the local token cue from how close it is to a matching name."""

import sys
from pathlib import Path

import dense_three_subject_state as cap
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

p, s = cap.pool, cap.s
f = p.f
SCRIPT = Path(__file__)
ROOT = cap.ROOT / "fit"
BEFORE, CURRENT = TIMINGS = ("before", "current")
solver = isolated(p)
solver.features = lambda x: x


def marker(c):
    if c not in f.CUTS:
        raise ValueError("Wrong cut")
    return ROOT / (c + ".json")


def path(c, k, a):
    if k not in TIMINGS or a not in p.ORDER:
        raise ValueError("Unknown state test")
    return ROOT / (c + "-" + k + "-" + a + ".f32")


def config(c):
    return {
        "script": checksum(SCRIPT),
        "probe": checksum(cap.SCRIPT),
        "training": checksum(p.SCRIPT),
        "capture": read(cap.marker(c))["digest"],
        "comparison": read(p.marker(c))["digest"],
    }


def checked(c, file=None):
    doc = f.STORE.load(file or marker(c), config(c))
    if set(doc) != set(TIMINGS):
        raise ValueError("Missing timing control")
    prev = p.checked(c)["rows"][p.POOL]
    for k, v in doc.items():
        if (
            set(v["rows"]) != set(p.ORDER)
            or v["files"] != {a: checksum(path(c, k, a)) for a in p.ORDER}
            or v["rows"][p.POOL] != prev
        ):
            raise ValueError("Changed control or file")
        for a, rows in v["rows"].items():
            if path(c, k, a).stat().st_size != 128 or len(rows) != 2:
                raise ValueError("Missing scores")
            for r in rows:
                f.prior.a.ensure_bounds(r, [192] * 6 + [96, 96])
                old, new, both, gain, loss, stayed, mismatch, equal = r
                if (
                    old != both + loss
                    or new != both + gain
                    or new != mismatch + equal
                    or new + stayed > 192
                    or old + gain > 192
                ):
                    raise ValueError("Incorrect address counts")
    return doc


def features(local, subject, timing):
    import numpy as np

    if timing == BEFORE:
        local = np.pad(local[:, :-1], ((0, 0), (1, 0), (0, 0)))
    elif timing != CURRENT:
        raise ValueError("Unregistered condition")
    return np.concatenate((local, subject), axis=2)


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    raw = np.fromfile(
        cap.checked(c), dtype="<f4", count=cap.N * (cap.SIZE // 4)
    ).reshape(cap.N, -1)
    lengths = np.array([len(x) - 2 for x in cap.inputs()])
    local = raw[:, cap.cap.SIZE // 4 :].reshape(cap.N, 512, 28)
    x = raw[:, 18 : cap.cap.SIZE // 4].reshape(cap.N, 512, 4)
    subject = p.features(x)[:, :, 28:].copy()
    targets = f.targets()
    ids = np.array([i for a, i in cap.selected() if a == 0])
    labels = targets[ids[:768]]
    held = np.r_[p.d.N - p.d.HELD : p.d.N, p.d.TRAIN : p.d.TRAIN + p.d.HELD]
    y = targets[held, 0]
    z = s.changed_targets(s.panel.before(), s.panel.checked()["prompts"], y)
    mask = np.flatnonzero(y >= 0)
    if (
        not np.array_equal(ids[768:], held[mask])
        or not np.array_equal(lengths[768:1152], lengths[1152:])
        or len(mask) != 384
    ):
        raise ValueError("Misaligned subjects")

    ROOT.mkdir(exist_ok=True, parents=True)
    out = {}
    for k in TIMINGS:
        feat = features(local, subject, k)
        rows = solver.learn(feat[:768], lengths[:768], labels)
        for a, v in rows.items():
            path(c, k, a).write_bytes(v.tobytes())
        weights = {a: np.fromfile(path(c, k, a), dtype="<f4") for a in p.ORDER}
        selected = solver.predict(feat[768:], lengths[768:], weights)
        scores = {}
        for a, v in selected.items():
            first, second = np.full_like(y, -1), np.full_like(z, -1)
            first[mask], second[mask] = v[:384], v[384:]
            scores[a] = s.comparisons(y, z, first, second)
        out[k] = {
            "files": {a: checksum(path(c, k, a)) for a in p.ORDER},
            "rows": scores,
        }
        print("Replayed locations", c, k, scores, flush=True)
    if config(c) != cfg:
        raise ValueError("Changed controls")
    f.STORE.save(marker(c), cfg, out, lambda file: checked(c, file))


def job(c):
    from campaign import Work

    return Work(
        "subject-map-local-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--subject-local", c),
        (cap.marker(c),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
