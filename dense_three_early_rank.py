"""Rank equal-byte cuts across all blocks before the comparison, using fit states only."""

import math
import random
from pathlib import Path

import dense_three_group_screen as screen
from binding_portable import checksum
from width_study import read

# Load the shared study dependencies before loading the capture wrapper.
import dense_three_early_states as states  # isort: skip

SCRIPT = Path(__file__)
READY = states.ROOT / "ranking.json"
fit = states.fit
GROUP, W = screen.GROUP, fit.W
SIZES = tuple(n // GROUP for n in states.WIDTHS)
BUDGETS = (26, 53, 106)
PLAIN, ENERGY, PAIRED, CONTROL = ARMS = ("plain", "diagonal", "paired", "random")
SEED = 315523


def config():
    return {
        "script": checksum(SCRIPT),
        "captures": read(states.READY)["digest"],
        "model": read(fit.READY)["digest"],
        "upstream": [
            checksum(z.SCRIPT) for z in (states, screen, fit, screen.local.prior)
        ],
        "budgets": list(BUDGETS),
        "groups": list(SIZES),
        "seed": SEED,
    }


def partitions():
    import numpy as np

    indices = states.reasoning()
    training, check = [], []
    for test in (False, True):
        ix = [
            j
            for j, (_, q) in enumerate(indices)
            if (q.group.split("-")[-1] == "3") == test
        ]
        basis = screen.local.prior.contrasts([indices[i][1] for i in ix])
        cmd = np.arange(256, 288) if test else np.arange(192, 256)
        (check if test else training).extend([ix, basis.astype(np.float32), cmd])
    return training, check


def measure(parts, partition):
    import numpy as np

    ix, basis, cmd = partition
    changes = np.stack([basis @ z[ix] for z in parts])
    return np.stack(
        [screen.gram(parts[:, ix]), screen.gram(changes), screen.gram(parts[:, cmd])]
    )


def responses(gg, base, adapters, i, hidden, splits):
    import numpy as np

    key = f"blk.{i}.ffn_down.weight"
    weights = base[key]
    d = gg.quants.dequantize(weights.data.reshape(W, -1), weights.tensor_type).astype(
        np.float32
    )
    a, b = key + screen.w.A, key + screen.w.B
    if a in adapters or b in adapters:
        d += (2 / adapters[a].shape[0]) * (adapters[b] @ adapters[a])
    if d.shape != (W, states.WIDTHS[i]) or weights.tensor_type.name != "Q3_K":
        raise ValueError("Unexpected early layout")
    parts = np.empty((SIZES[i], states.N, W), dtype=np.float32)
    for g, block in enumerate(parts):
        s = slice(g * GROUP, (g + 1) * GROUP)
        block[:] = hidden[:, s] @ d[:, s].T
    intact = hidden[:8] @ d.T
    if (
        not np.isfinite(parts).all()
        or np.linalg.norm(intact) <= 0
        or np.linalg.norm(parts[:, :8].sum(0) - intact) > 1e-5 * np.linalg.norm(intact)
    ):
        raise ValueError("Incomplete decomposition")
    return [measure(parts, split) for split in splits]


def matrices():
    import numpy as np

    import bit_tensors

    paths = fit.parent()
    ref = fit.checked()["files"][fit.BASE]
    verify = fit.local.cut.depth.tr.r.t.a.verify
    verify(ref, paths)
    gg = bit_tensors.library()
    model, side = [gg.GGUFReader(str(p)) for p in paths]
    if (
        tuple(model.fields[fit.KEY].contents()[:13]) != states.WIDTHS
        or side.fields["adapter.lora.alpha"].contents() != 2
    ):
        raise ValueError("Wrong model")
    base = {t.name: t for t in model.tensors}
    adapters = {t.name: t.data.astype(np.float32) for t in side.tensors}
    x = np.memmap(
        states.checked(), dtype="<f4", mode="r", shape=(states.N, states.STRIDE // 4)
    )
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite calibration states")
    splits = partitions()
    offset = 0
    phases = [[], []]
    for i, n in enumerate(states.WIDTHS):
        out = responses(gg, base, adapters, i, x[:, offset : offset + n], splits)
        for phase, values in zip(phases, out, strict=True):
            phase.append(values)
        offset += n
        print("Verified contribution matrix", i, n, flush=True)
    if offset != x.shape[1] - 1:
        raise ValueError("Bad channel index")
    verify(ref, paths)
    return phases


def path(train, arm, budget):
    """Greedy marginal cost. The random control preserves every paired layer count."""
    import numpy as np

    sizes = [g.shape[-1] for g in train]
    if (
        arm not in ARMS
        or not 0 < budget <= sum(n // 2 for n in sizes)
        or any(
            g.shape != (3, n, n) or not np.isfinite(g).all()
            for g, n in zip(train, sizes, strict=True)
        )
    ):
        raise ValueError("Unexpected selection")
    if arm == CONTROL:
        rng = random.Random(SEED)
        shuffled = [rng.sample(range(n), n) for n in sizes]
        return [(i, shuffled[i][k]) for i, k in path(train, PAIRED, budget)]
    gram = [(g[[0, 2]] if arm == PLAIN else g).mean(0) for g in train]
    marginal = [np.diag(g).copy() for g in gram]
    counts = [0] * len(sizes)
    selected = []
    for _ in range(budget):
        cost, i, k = min(
            (float(x.min()), j, int(x.argmin())) for j, x in enumerate(marginal)
        )
        if not math.isfinite(cost):
            raise ValueError("No eligible layer")
        selected.append((i, k))
        counts[i] += 1
        marginal[i][k] = math.inf
        if arm != ENERGY:
            marginal[i] += 2 * gram[i][k]
        if counts[i] >= sizes[i] // 2:
            marginal[i][:] = math.inf
    return selected


def loss(grams, selected):
    """Compute RMS relative discrepancy over blocks. No cross-block additivity assumed."""
    import numpy as np

    energy = np.zeros(3)
    for i, g in enumerate(grams):
        ids = [k for j, k in selected if j == i]
        energy += g[:, ids, :][:, :, ids].sum((1, 2))
    if not np.isfinite(energy).all() or np.min(energy) < -1e-5:
        raise ValueError("Negative energy")
    return np.sqrt(np.maximum(energy, 0) / len(grams)).tolist()


def checked(file=READY):
    doc = fit.local.STORE.load(file, config())
    if set(doc) != set(ARMS):
        raise ValueError("Missing schedule")
    for sets in doc.values():
        if set(sets) != set(map(str, BUDGETS)):
            raise ValueError("Wrong removal costs")
        previous = []
        for budget in BUDGETS:
            selected, train, check = sets[str(budget)]
            if (
                len(selected) != budget
                or selected[: len(previous)] != previous
                or len(set(map(tuple, selected))) != budget
                or any(
                    i not in range(len(SIZES)) or k not in range(SIZES[i])
                    for i, k in selected
                )
                or any(
                    sum(j == i for j, _ in selected) > n // 2
                    for i, n in enumerate(SIZES)
                )
                or len(train) != 3
                or len(check) != 3
                or not all(0 <= v < math.inf for v in train + check)
            ):
                raise ValueError("Changed selection")
            previous = selected
    for budget in map(str, BUDGETS):
        if sorted(i for i, _ in doc[PAIRED][budget][0]) != sorted(
            i for i, _ in doc[CONTROL][budget][0]
        ):
            raise ValueError("Unmatched random control")
    return doc


def run():
    if READY.exists():
        return checked()
    cfg = config()
    train, check = matrices()
    result = {}
    for arm in ARMS:
        steps = path(train, arm, max(BUDGETS))
        result[arm] = {}
        for n in BUDGETS:
            # The result store fingerprints repr before and after the JSON round trip.
            ids = [list(pair) for pair in steps[:n]]
            result[arm][str(n)] = [ids, loss(train, ids), loss(check, ids)]
            print(arm, n, result[arm][str(n)][2], flush=True)
    fit.local.STORE.save(READY, cfg, result, checked)


def job():
    from campaign import Work

    return Work(
        "early-products-rank",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--early-products-rank",
        ),
        (states.READY, fit.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
