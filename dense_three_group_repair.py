"""Can a low-rank correction of the kept FFN output replace removed groups?"""

import math
from pathlib import Path

import dense_three_group_screen as screen
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = screen.ROOT / "repair"
READY = ROOT / "errors.json"
RANKS = (8, 32, 128)
ARMS = ("plain", "paired", "shuffle")
RIDGE = 0.001
SEED = 13715
W = screen.local.W


def config():
    return {
        "script": checksum(SCRIPT),
        "source": read(screen.READY)["digest"],
        "assembly": checksum(screen.SCRIPT),
        "arms": list(ARMS),
        "ranks": list(RANKS),
        "ridge": RIDGE,
        "seed": SEED,
    }


def features(y, qs, split, test):
    import numpy as np

    flags, held = split
    q = np.flatnonzero(flags == test)
    cmd = np.flatnonzero(held == test) + len(flags)
    basis = screen.local.prior.contrasts([qs[i] for i in q])
    return y[q], basis @ y[q], y[cmd]


def design(x, y, arm):
    """Scale each training source by its intact norm. Shuffle only inside a source."""
    import numpy as np

    if arm not in ARMS or len(x) != 3 or len(y) != 3:
        raise ValueError("Unknown design")
    rng = np.random.default_rng(SEED)
    rows, targets = [], []
    for i, (kept, lost) in enumerate(zip(x, y, strict=True)):
        if i == 1 and arm == "plain":
            continue
        norm = np.linalg.norm(kept + lost)
        if not 0 < norm < math.inf:
            raise ValueError("No signal")
        rows.append(kept / norm)
        targets.append((rng.permutation(lost) if arm == "shuffle" else lost) / norm)
    return np.vstack(rows).astype(float), np.vstack(targets).astype(float)


def reduced(x, y, rank):
    """Reduced-rank ridge. Project onto the best predictable output directions."""
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve, eigh

    if (
        x.shape != y.shape
        or x.ndim != 2
        or not 0 < rank <= min(x.shape)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid fit")
    gram = x @ x.T
    penalty = RIDGE * np.trace(gram) / len(x)
    if penalty <= 0:
        raise ValueError("No input")
    gram.flat[:: len(x) + 1] += penalty
    dual = cho_solve(cho_factor(gram, lower=True), y)
    score = y.T @ (y - penalty * dual)
    _, direction = eigh(score, subset_by_index=[x.shape[1] - rank, x.shape[1] - 1])
    v = direction[:, ::-1]
    return x.T @ (dual @ v), v.T


def path(k, arm, rank):
    return ROOT / f"{k}-{arm}-{rank}.bin"


def roundtrip(k, arm, rank, left, right):
    import numpy as np

    dest = path(k, arm, rank)
    tmp = dest.with_suffix(".pending")
    packed = np.stack([left[:, :rank].T, right[:rank]]).astype("<f2")
    if packed.shape != (2, rank, W) or not np.isfinite(packed).all():
        raise ValueError("Bad factors")
    packed.tofile(tmp)
    loaded = np.fromfile(tmp, dtype="<f2").reshape(packed.shape)
    if not np.array_equal(loaded, packed):
        raise ValueError("Reload failed")
    tmp.replace(dest)
    a, b = loaded.astype(np.float32)
    return a.T, b, checksum(dest)


def errors(residual, norms):
    import numpy as np

    return [
        float(np.linalg.norm(e) / n) for e, n in zip(residual, norms, strict=True)
    ]


def assess(parts, qs, split, plans):
    import numpy as np

    full = parts.sum(0, dtype=float)
    norms = [np.linalg.norm(v) for v in features(full, qs, split, True)]
    results = {}
    for k in screen.COUNTS:
        ids, _, expected = plans[str(k)]["joint"]
        lost = parts[ids].sum(0, dtype=float)
        kept = full - lost
        x = features(kept, qs, split, False)
        y = features(lost, qs, split, False)
        baseline = errors(features(lost, qs, split, True), norms)
        if not np.allclose(expected, baseline, rtol=0.0001, atol=1e-6):
            raise ValueError("Could not replay group removal")
        rows = {}
        for arm in ARMS:
            left, right = reduced(*design(x, y, arm), max(RANKS))
            rows[arm] = {}
            for rank in RANKS:
                a, b, fingerprint = roundtrip(k, arm, rank, left, right)
                predicted = (kept.astype(np.float32) @ a) @ b
                err = errors(features(lost - predicted, qs, split, True), norms)
                rows[arm][str(rank)] = [err, fingerprint]
            print("Verified", k, arm, [r[0] for r in rows[arm].values()], flush=True)
        results[str(k)] = rows
    return results


def checked(file=READY):
    screen.checked()
    doc = screen.local.STORE.load(file, config())
    if set(doc) != set(map(str, screen.COUNTS)):
        raise ValueError("Incomplete budgets")
    for k, arms in doc.items():
        if set(arms) != set(ARMS):
            raise ValueError("Missing control")
        for arm, rows in arms.items():
            if set(rows) != set(map(str, RANKS)):
                raise ValueError("Missing rank")
            for r, (err, sha) in rows.items():
                p = path(k, arm, r)
                if (
                    len(err) != 3
                    or not all(0 <= e < math.inf for e in err)
                    or p.stat().st_size != 4 * int(r) * W
                    or checksum(p) != sha
                ):
                    raise ValueError("Changed reconstruction")
    return doc


def run():
    if READY.exists():
        return checked()
    ref = screen.checked()
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    # Run the frozen group computation with the fitting step as its consumer.
    source = isolated(screen)
    source.matrices = lambda *args: assess(*args, ref["plans"])
    results, protected, drift, total, layer = source.contributions()
    if (
        protected != ref["protected"]
        or abs(drift - ref["drift"]) > 1e-5
        or total != ref["ffn"]
        or layer != ref["layer"]
        or cfg != config()
    ):
        raise ValueError("Changed screen")
    screen.local.STORE.save(READY, cfg, results, checked)


def job():
    from campaign import Work

    return Work(
        "sketch-group-repair",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--group-repair"),
        (screen.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
