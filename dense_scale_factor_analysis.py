"""Decompose signed decisions and residuals across crossed premises and instructions."""

import math
from pathlib import Path

import dense_scale_factor_trace as tr
from binding_portable import checksum
from dense_switch_fit import response
from width_study import read

SCRIPT = Path(__file__)
READY = tr.ROOT / "analysis.json"
H = ((1, 1, 1, 1), (-1, -1, 1, 1), (-1, 1, -1, 1), (1, -1, -1, 1))
LABELS = ("mean", "premise", "instruction", "product")
SITES = 53
OUTPUTS = 10
REF = tr.c.BASE
MODELS = tr.ORDER[:-1]
SYMBOLS = {"word": (4, 5), "ab": (0, 1), "ba": (1, 0)}
COUNTS = {"train": 72, tr.trial.TAG: 96, tr.trial.OTHER: 96}


def config():
    return {
        "analysis": checksum(SCRIPT),
        "capture": checksum(tr.SCRIPT),
        "sets": [read(tr.stage().marker(m))["digest"] for m in tr.ORDER],
    }


def indices(qs):
    import numpy as np

    by = {}
    for i, q in enumerate(qs):
        key = q.group, q.code
        slot = q.side, q.direction
        group = by.setdefault(key, {})
        if (
            q.code not in SYMBOLS
            or slot in group
            or response(q, q.answer) != (1 if q.side == q.direction else -1)
        ):
            raise ValueError("Duplicate prompt or wrong polarity")
        group[slot] = i
    cells = ((0, 0), (0, 1), (1, 0), (1, 1))
    if not by or any(set(g) != set(cells) for g in by.values()):
        raise ValueError("Incomplete crossed design")
    return np.array([[g[k] for k in cells] for g in by.values()])


def components(ordered):
    import numpy as np

    values = np.asarray(ordered, dtype=np.float64)
    if values.ndim < 2 or values.shape[1] != 4 or not np.isfinite(values).all():
        raise ValueError("Expected finite groups of four")
    return np.einsum("ij,nj...->ni...", H, values) * 0.25


def margins(qs, rows, idx):
    import numpy as np

    x = np.array(
        [
            float(r[i]) - float(r[j])
            for q, r in zip(qs, rows, strict=True)
            for i, j in [SYMBOLS[q.code]]
        ]
    )[idx]
    coef = components(x)
    if not np.allclose(coef @ H, x, atol=1.0e-10, rtol=0):
        raise ValueError("Could not reconstruct signed choices")
    return coef


def score(coef):
    import numpy as np

    return int(np.all((coef @ H) * H[3] > 0, axis=1).sum())


def diagnose(base, coef):
    same = coef.copy()
    same[:, 0] = 0
    out = [int((coef[:, 3] > 0).sum()), score(coef), score(same)]
    restored = coef.copy()
    for k in range(4):
        changed = coef.copy()
        restored[:, k] = changed[:, k] = base[:, k]
        out.append(score(changed))
    if not (restored == base).all():
        raise ValueError("Failed margin restoration")
    return out + [score(restored)]


def compare(a, b):
    import numpy as np

    def dot(x, y):
        return np.einsum("ncw,ncw->c", x, y)

    aa, bb = dot(a, a), dot(b, b)
    if not (np.all(aa > 0) and np.all(bb > 0)):
        raise ValueError("Zero energy component")
    diff = b - a
    return np.stack(
        (dot(diff, diff) / aa, dot(a, b) / np.sqrt(aa * bb), np.sqrt(bb / aa)), axis=1
    ).tolist()


def states(m):
    import numpy as np

    z = tr.stage()
    doc = z.checked(m, verify=True)
    width = tr.f.W
    size = width * SITES + OUTPUTS
    if size * 4 != tr.c.trace.stride(tr.c.W):
        raise ValueError("Unexpected trace width")
    raw = np.memmap(
        z.marker(m).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(tr.TOTAL + len(z.REPEATS), size),
    )[: tr.TOTAL]
    if not np.array_equal(raw[:, -OUTPUTS:], doc["rows"]):
        raise ValueError("Stored logits changed")
    for i in range(0, tr.TOTAL, 64):
        if not np.isfinite(raw[i : i + 64]).all():
            raise ValueError("Invalid state")
    return raw[:, :-OUTPUTS].reshape(tr.TOTAL, SITES, width), raw[:, -OUTPUTS:]


def collect():
    result = {}
    original, logits = states(REF)
    for m in MODELS:
        current, z = (original, logits) if m == REF else states(m)
        result[m] = {}
        start = 0
        for name in tr.PANEL:
            qs = tr.questions(name)
            idx = indices(qs)
            area = slice(start, start + len(qs))
            base = margins(qs, logits[area], idx)
            target = margins(qs, z[area], idx)
            depths = []
            if m != REF:
                for site in range(SITES):
                    a = components(original[area, site][idx])
                    b = components(current[area, site][idx])
                    depths.append(compare(a, b))
            result[m][name] = {"score": diagnose(base, target), "depth": depths}
            start = area.stop
        print(
            "Verified components",
            m,
            [result[m][k]["score"] for k in tr.PANEL],
            flush=True,
        )
    tr.stage().checked(tr.c.RESET, verify=True)
    return result


def validate(data):
    if set(data) != set(MODELS):
        raise ValueError("Missing model")
    for m, results in data.items():
        if set(results) != set(COUNTS):
            raise ValueError("Missing panel")
        for name, res in results.items():
            values, depth = res["score"], res["depth"]
            clean = data[REF][name]["score"][1]
            if (
                len(values) != 8
                or any(type(v) is not int or not 0 <= v <= COUNTS[name] for v in values)
                or values[-1] != clean
                or values[1] > values[0]
                or (m == REF and values[3:] != [clean] * 5)
            ):
                raise ValueError("Inconsistent margin counts")
            if len(depth) != (0 if m == REF else SITES):
                raise ValueError("Missing sites")
            for site in depth:
                if len(site) != 4:
                    raise ValueError("Missing component")
                for err, cos, ratio in site:
                    if (
                        not all(math.isfinite(v) for v in (err, cos, ratio))
                        or err < 0
                        or abs(cos) > 1 + 1e-9
                        or ratio <= 0
                        or not math.isclose(
                            err,
                            1 + ratio**2 - 2 * ratio * cos,
                            abs_tol=1.0e-9,
                            rel_tol=1.0e-9,
                        )
                    ):
                        raise ValueError("Invalid alignment")
    return data


def checked(path=READY):
    return validate(tr.j.c.load(path, config()))


def job():
    from campaign import Work

    return Work(
        "factor-states-analysis",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--factor-states"),
        (tr.stage().marker(tr.c.RESET),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if READY.is_file():
            checked()
        else:
            cfg = config()
            data = collect()
            tr.j.c.save(READY, cfg, data, checked)
