"""Test whether estimating a hidden bit conveys when enough evidence is present."""

import itertools
import sys
from pathlib import Path

import dense_sufficiency_fit as base
from binding_portable import checksum
from followups import row
from width_study import read

game, fit = base.game, base.fit
PRE, POST = ("input", "activation")
START = "**Can predicting a hidden bit reveal whether it is knowable?**"


def marker(k):
    if k not in game.FILES:
        raise ValueError("Unexpected game layout")
    return base.marker(k).with_name("signed.json")


def config(k):
    return {
        "method": checksum(Path(__file__)),
        "source": base.config(k),
        "game": checksum(Path(game.game.__file__)),
        "earlier": read(base.marker(k))["digest"],
        "controls": 1296,
    }


def labels():
    import numpy as np

    rows = game.teacher.checked()[0]["2048"]["rows"]
    values = []
    for offset, qs in [
        (0, game.game.tasks()),
        (4, game.game.tasks(8, game.SEED, True)),
    ]:
        for i, ((b, goal, probe), _, target) in enumerate(qs):
            if probe == "open":
                continue
            if offset == 0:
                reply, _, done = rows[i]
                decoded = game.game.decode(reply, probe)
                if not done or decoded != target:
                    raise ValueError("Teacher did not supply verified bits")
                target = decoded
            values.extend(
                ((b + offset, goal, probe, j), {"0": -1, "1": 1, "?": 0}[x])
                for j, x in enumerate(target)
            )
    for (key, v), (item, _, _, label) in zip(values, game.items(), strict=True):
        if key != item or v * v != label:
            raise ValueError("Certainty or board alignment mismatch")
    return np.array([v for _, v in values], dtype=float)


def controls(y):
    import numpy as np

    if y.shape != (96,) or not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("Expected four training boards")
    a = y.reshape(4, 2, 3, 4)
    sizes = (a * a).sum(-1)
    if np.any(a.sum(-1)) or not np.all(np.sort(sizes, axis=-1) == [0, 2, 4]):
        raise ValueError("Unbalanced probe")
    groups = [
        np.flatnonzero(
            ((sizes == level) & (np.arange(2)[None, :, None] == goal)).ravel()
        )
        for goal in range(2)
        for level in (2, 4)
    ]
    flips = np.ones((1296, 24))
    for row_i, choice in enumerate(
        itertools.product(itertools.combinations(range(4), 2), repeat=4)
    ):
        for g, j in zip(groups, choice, strict=True):
            flips[row_i, g[list(j)]] = -1
    return np.repeat(flips, 4, axis=1).T * y[:, None]


def ranking(truth, confidence):
    import numpy as np

    if (
        truth.shape != (192,)
        or confidence.ndim != 2
        or len(confidence) != 192
        or not np.isfinite(confidence).all()
    ):
        raise ValueError("Invalid scoring panel")
    paired = (truth**2).reshape(8, 2, 12)
    diff = paired[:, 0] - paired[:, 1]
    if np.count_nonzero(diff) != 64:
        raise ValueError("Different switch counts")
    scores = confidence.reshape(8, 2, 12, -1)
    return (((scores[:, 0] - scores[:, 1]) * diff[:, :, None]) > 0).sum((0, 1))


def score(truth, m):
    import numpy as np

    rank = ranking(truth, m * m)
    bit = (m * truth[:, None] > 0).sum(0)
    certain = np.abs(m) > 0.5
    correct = np.where(certain, np.sign(m), 0) == truth[:, None]
    decoded = correct.reshape(8, 2, 3, 4, -1)
    certainty = certain == (truth[:, None] != 0)
    stable = (truth**2).reshape(8, 2, 12)
    stable = stable[:, 0] == stable[:, 1]
    same = certainty.reshape(8, 2, 12, -1).all(1)[stable].sum(0)
    return np.stack(
        [
            rank,
            bit,
            decoded.all(3).sum((0, 1, 2)),
            certainty.sum(0),
            same,
            decoded.all((1, 2, 3)).sum(0),
            correct.sum(0),
        ],
        axis=1,
    )


def evaluate(x, y):
    import numpy as np

    if len(x) != game.N or len(y) != game.N or not np.isfinite(x).all():
        raise ValueError("Missing histories")
    n = game.TRAIN
    train, check = y[:n], y[n:]
    # Solve the common ridge system once for the 96 observations.
    basis = fit.ridge(x[:n], np.eye(n))
    targets = np.column_stack((train, controls(train), train**2))
    projection = (x[n:] @ basis.T) @ targets
    contrasts = base.train(x[:n], train**2)[0]
    alternative = np.column_stack((projection[:, -1], x[n:] @ contrasts))
    actual = score(check, projection[:, :-1])
    null = np.sort(actual[1:], axis=0)
    return {
        "signed": actual[0].tolist(),
        "middle": null[648].tolist(),
        "high": null[1231].tolist(),
        "direct": ranking(check, alternative).tolist(),
    }


def passes(d):
    limits = [64, 96, 48, 192, 32, 8, 192]
    if (
        set(d) != {"signed", "middle", "high", "direct"}
        or len(d["direct"]) != 2
        or any(type(a) != int or not 0 <= a <= 64 for a in d["direct"])
    ):
        raise ValueError("Incomplete controls")
    for key in ("signed", "middle", "high"):
        if len(d[key]) != len(limits) or any(
            type(a) != int or not 0 <= a <= n
            for a, n in zip(d[key], limits, strict=True)
        ):
            raise ValueError("Invalid counts")
    if any(a > b for a, b in zip(d["middle"], d["high"], strict=True)):
        raise ValueError("Reversed percentiles")
    x = d["signed"]
    return (
        x[0] >= 48
        and x[0] > max(d["direct"])
        and all(x[i] > d["high"][i] for i in range(3))
    )


def checked(k, file=None):
    d = game.c.load(file or marker(k), config(k))
    if set(d) != {PRE, POST} or d[POST]["direct"][1] != base.checked(k)["game"][0]:
        raise ValueError("Earlier ranking changed")
    for rowdata in d.values():
        passes(rowdata)
    return d


def inputs(k):
    import numpy as np

    import bit_tensors

    game.capture(k).check(k)
    stage = base.inputs(k)[0]
    info, (model, adapter) = stage.prior.pack.verify(k)
    width = info["widths"][-1]
    cfg = read(stage.marker(k))["config"]
    if (
        cfg["width"] != width
        or checksum(model) != cfg["model"]
        or checksum(adapter) != cfg["adapter"]
    ):
        raise ValueError("Mismatch between captured states and weights")
    raw = np.fromfile(
        stage.trace(k), dtype="<f4", count=game.N * (width + fit.DIM)
    ).reshape(game.N, -1)
    z, r = raw[:, :width].copy(), raw[:, width:].copy()
    gg = bit_tensors.library()
    mats = {t.name: t.data for t in gg.GGUFReader(str(adapter)).tensors}
    tables = {t.name: t for t in gg.GGUFReader(str(model)).tensors}
    down = fit.unpack(gg, tables["blk.25.ffn_down.weight"])
    state = fit.reconstruct(gg, k, z, r, down, mats, len(z))
    return {
        PRE: state * tables["blk.25.ffn_norm.weight"].data.ravel(),
        POST: z.astype(float),
    }


def run(k):
    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    y = labels()
    out = {name: evaluate(x, y) for name, x in inputs(k).items()}
    game.c.save(marker(k), cfg, out, lambda path: checked(k, path))
    print("Verified signed bit test", k, out, flush=True)


def report():
    rows = []
    for k in game.FILES:
        if not marker(k).exists():
            continue
        results = checked(k)
        for site in (PRE, POST):
            d = results[site]
            for method in ("signed", "middle", "high"):
                extra = (
                    [*d["direct"], "yes" if passes(d) else "no"]
                    if method == "signed"
                    else ["—"] * 3
                )
                rows.append(row(k, site, method, *d[method], *extra))
    if not rows:
        return []
    return [
        START
        + " [Fit the 120B teacher’s signed values on four boards](ACTIVATIONS.md#can-a-student-tell-whether-it-knows-a-bit-by-predicting-its-value). Test eight boards with a new matching pattern. Input is the reconstructed normalized input of the last feed-forward block. Activation is the stored input to its down projection. Middle and High show the median and 95th percentile of 1,296 matched sign reversals for each measure. The control columns can come from different fits.",
        "",
        "| File | Site | Fit | Switch /64 | Sign /96 | Tables /48 | Certainty /192 | Stable /32 | Boards /8 | Exact /192 | Direct /64 | Contrast /64 | Pass |",
        "|---|---|---|" + "---:|" * 10,
        *rows,
        "",
        "Switch ranks two goals by squared predicted value. Direct and Contrast rank them using certainty regression or the earlier paired differences. Sign scores every determined result. Exact needs the correct value or an explicit unknown. A table requires four exact outcomes. A stable pair requires correct certainty for both unchanged goals. These are readout scores on fixed histories. The student has yet to play a game with this procedure.",
        "",
    ]


def jobs():
    from campaign import Work

    for k in game.FILES:
        yield Work(
            "game-signed-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--game-signed", k),
            (base.marker(k),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
