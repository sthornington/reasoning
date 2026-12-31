"""Compare native changes and the two factors of the recipient edit before and after answering."""

import math
from pathlib import Path

import dense_scale_after_trace as a
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

d, c, j, z, s = a.d, a.c, a.j, a.z, a.s
SCRIPT = Path(__file__)
READY = a.ROOT / "response.json"
START = "**Does the decision write persist after the answer?**"
KINDS = ("all", *a.t.KINDS)
SLOTS = a.POSITIONS[:3]


def deps():
    return tuple(module.stage().marker(m) for module in (a, z) for m in module.ORDER)


def config():
    return {
        "code": checksum(SCRIPT),
        "sources": [read(f)["digest"] for f in deps()],
        "edit": read(d.READY)["digest"],
        "probe": checksum(d.SCRIPT),
    }


def checked(file=READY):
    doc = j.c.load(file, config())
    for name, regions, slots, n in (
        ("fit", ("all",), a.POSITIONS, a.N),
        ("test", KINDS, SLOTS, a.t.N),
    ):
        part = doc[name]
        if set(part) != set(regions):
            raise ValueError("Missing domains")
        for k, block in part.items():
            expect = n if k == "all" else n // 4
            if set(block) != set(slots):
                raise ValueError("Missing position")
            for vals in block.values():
                if (
                    len(vals) != (8 if name == "fit" else 13)
                    or vals[0] != expect
                    or not all(math.isfinite(y) and y >= 0 for y in vals)
                    or any(type(v) is not int or v > expect for v in vals[5:8])
                    or vals[3] > vals[4]
                ):
                    raise ValueError("Bad measurement")
    return doc


def states(stage, m, k):
    import numpy as np

    y = d.t.trace(stage, m)[:, k * d.f.W : (k + 1) * d.f.W].copy()
    if not np.isfinite(y).all() or len(y) != stage.TOTAL:
        raise ValueError("Bad recorded states")
    return y


def factors(stage, arms, reader):
    import numpy as np

    original = states(stage, arms[0], d.K)
    for m in arms[1:]:
        if not np.array_equal(original, states(stage, m, d.K)):
            raise ValueError("Later edits changed their branch inputs")
    return d.l.normalize(original) @ reader


def opposition(left, right):
    import numpy as np

    base = np.linalg.norm(left - right)
    if not base > 0:
        raise ValueError("No contrast")
    return float(np.linalg.norm(left + right) / base)


def recorded(stage, layer):
    ref = states(stage, "silent", layer).astype(float)
    return tuple(states(stage, m, layer) - ref for m in ("own", "inverse"))


def summary(data, old, new, norm):
    import numpy as np

    level = np.abs(np.prod(data, axis=1)) / norm
    return [
        len(level),
        *map(float, np.median(np.abs(data), axis=0)),
        float(np.median(level)),
        float(np.percentile(level, 90)),
        int(np.sum(old)),
        int(np.sum(new)),
        int(np.sum(old & new)),
    ]


def stops(stage, m, qs, n):
    import numpy as np

    wins = list(map(c.trace.winner, stage.checked(m)["rows"]))
    if len(wins) != stage.TOTAL:
        raise ValueError("Missing choices")
    return np.array(
        [w in z.options(qs[i]) if i < n else w == z.EOS for i, w in enumerate(wins)]
    )


def measure(stage, qs, arms, slots, kinds, reader, norm, value):
    import numpy as np

    n = len(qs)
    features = factors(stage, arms, reader)
    before = stops(stage, c.BASE, qs, n)
    after = stops(stage, "own", qs, n)
    if "inverse" in arms:
        local = recorded(stage, d.K + 1)
        final = recorded(stage, 51)
    result = {}
    for family in kinds:
        result[family] = {}
        indices = np.array([i for i, q in enumerate(qs) if family in ("all", q.kind)])
        for k, tag in enumerate(slots):
            ix = indices + k * n
            rows = features[ix]
            vals = summary(rows, before[ix], after[ix], norm)
            if "inverse" in arms:
                left, right = [u[ix] for u in local]
                target = np.prod(rows, axis=1)[:, None] * value
                scale = np.linalg.norm(value) * norm
                level = np.linalg.norm(left, axis=1) / scale
                vals.extend(
                    [
                        float(np.median(level)),
                        float(np.percentile(level, 90)),
                        float(np.linalg.norm(left - target) / np.linalg.norm(target)),
                        opposition(left, right),
                        opposition(*(u[ix] for u in final)),
                    ]
                )
            result[family][tag] = vals
    return result


def run():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked()
    cfg = config()
    for m in a.ORDER:
        a.validate(m)
    for m in z.ORDER:
        z.stage().checked(m, verify=True)
    doc = d.checked(verify=True)
    train, guard, w, rms = d.data()
    reader = d.h.adjust(train, guard, w)
    norm = float(np.median(np.abs(np.prod(train @ w, axis=1))))
    _, _, _, heads, gain = d.material(
        bit_tensors.library(), d.files("own"), doc["pair"]
    )
    value = d.a.design(heads, gain, rms, norm)
    out = {}
    for name, stage, qs, arms, slots, kinds in [
        ("fit", a.stage(), s.study()[s.TRAIN], a.ORDER, a.POSITIONS, ("all",)),
        ("test", z.stage(), a.t.panel().study()[s.TEST], z.ORDER, SLOTS, KINDS),
    ]:
        out[name] = measure(stage, qs, arms, slots, kinds, reader, norm, value)
        print("Measured branch direction", name, out[name]["all"], flush=True)
    j.c.save(READY, cfg, out, checked)


def job():
    from campaign import Work

    return Work(
        "after-answer-magnitudes",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--after-impact"),
        deps(),
    )


def report():
    if not READY.is_file():
        return []
    doc = checked()
    counts, impact = [], []
    for name, part in doc.items():
        for family, entries in part.items():
            for slot, val in entries.items():
                counts.append(
                    row(
                        name,
                        family,
                        slot,
                        val[0],
                        *(f"{x:.4f}" for x in val[1:5]),
                        *val[5:8],
                    )
                )
                if name == "test":
                    impact.append(row(family, slot, *(f"{x:.5f}" for x in val[8:])))
    return [
        START
        + " [Measurement](ACTIVATIONS.md#how-strongly-does-the-edit-fire-after-an-answer). First measures legal choices before an answer. The other rows measure immediate stops following an affirmative or negative answer in the requested format or the other format. Before, After and Both count successes in the unchanged and edited files. Premise and Rule are median absolute readings at layer 23. Product is their absolute product divided by the training opening median.",
        "",
        *table(
            "Split/Family/Position/Asked/Premise/Rule/Product median/Product p90/Before/After/Both",
            counts,
            3,
        ),
        "On the sealed transfer test the protected, reversed and muted files shared identical inputs at the branch. Size compares the observed change from muted with a typical training write. Error is the relative norm of prediction error. Opposition divides the norm of the summed changes by the norm of their difference. Zero means perfectly opposite writes. Final measures opposition after the last block.",
        "",
        *table(
            "Family/Position/Size median/Size p90/Error/Opposition/Final", impact, 2
        ),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
