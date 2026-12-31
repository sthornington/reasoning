"""Estimate a single certainty direction from differences of matched game states."""

import sys
from pathlib import Path

import dense_ready_fit as fit
import dense_sufficiency as game
from binding_portable import checksum
from followups import row
from width_study import read

ev, c = game.evidence, game.c
RULES = ("game", "shuffled", "reversed", "exhibits")
START = "**Can the same signal indicate when to stop gathering information?**"


def inputs(k):
    return (game.capture(k).stage(k), ev.capture(k).stage(k))


def marker(k):
    return game.ROOT / k / "transfer.json"


def frozen(k):
    return marker(k).with_name("game.bin")


def config(k):
    a, b = (read(s.marker(k)) for s in inputs(k))
    keys = ("layout", "parameters", "bytes", "model", "adapter", "width")
    if any(a["config"][key] != b["config"][key] for key in keys):
        raise ValueError("Changed model between tasks")
    return {
        "code": checksum(Path(__file__)),
        "ridge": checksum(Path(fit.__file__)),
        "game": game.config(),
        "captures": [[d["config"], d["digest"]] for d in (a, b)],
    }


def contrast(features, labels):
    import numpy as np

    n = len(features)
    if (
        n % 24
        or len(labels) != n
        or features.ndim != 2
        or not np.isfinite(features).all()
        or not np.isin(labels, [0, 1]).all()
    ):
        raise ValueError("Invalid board")
    y = labels.reshape(-1, 2, 12)
    x = features.reshape(-1, 2, 12, features.shape[1])
    diff = y[:, 0] - y[:, 1]
    if not np.all((diff == 1).sum(1) == 4) or not np.all((diff == -1).sum(1) == 4):
        raise ValueError("Missing balanced goal switches")
    return (x[:, 0] - x[:, 1]).reshape(n // 2, -1), diff


def train(features, labels):
    import numpy as np

    if len(features) != game.TRAIN:
        raise ValueError("Expected four teacher boards")
    x, y = contrast(features, labels)
    rng = np.random.default_rng(game.SEED)
    shuffled = np.stack([rng.permutation(row) for row in y])
    targets = np.column_stack([y.ravel(), shuffled.ravel()])
    return fit.ridge(x, targets)


def agreement(features, labels, w):
    import numpy as np

    x, y = contrast(features, labels)
    scores = (x @ w).reshape(y.shape)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite projection")
    good = scores * y > 0
    return [
        int(good.sum()),
        int((good.sum(1) > 4).sum()),
        float(np.mean(abs(scores[y == 0]))),
        float(np.mean(abs(scores[y != 0]))),
    ]


def search(scores):
    import numpy as np

    if scores.shape != (12, 2, 4) or not np.isfinite(scores).all():
        raise ValueError("Wrong relevance groups")
    neither, observed, card, both = scores.T
    singleton = np.maximum(card, observed)
    return [
        int((both > singleton).all(0).sum()),
        int(((both - card) > (observed - neither)).all(0).sum()),
    ]


def passed(rows):
    target = rows["game"]
    return (
        target[0] >= 48
        and target[4] >= 9
        and all(
            target[q] > rows[k][q] for k in ("shuffled", "reversed") for q in (0, 4)
        )
    )


def checked(k, path=None):
    import math

    record = c.load(path or marker(k), config(k))
    results = record["results"]
    if (
        set(results) != set(RULES)
        or record["fit"] != checksum(frozen(k))
        or any(
            len(v) != 6
            or not all(math.isfinite(q) and q >= 0 for q in v)
            or v[0] > 64
            or v[1] > 8
            or max(v[4:]) > 12
            for v in results.values()
        )
        or results["game"][0] + results["reversed"][0] > 64
    ):
        raise ValueError("Invalid transfer test")
    return results


def load(k, source, n):
    import numpy as np

    width = read(source.marker(k))["config"]["width"]
    raw = np.fromfile(source.trace(k), dtype="<f4", count=n * (width + game.cap.d.DIM))
    return raw.reshape(n, -1)[:, :width].astype("d")


def run(k):
    import numpy as np

    if marker(k).exists():
        return checked(k)
    game.capture(k).check(k)
    origin, dest = inputs(k)
    labels = np.array([x[-1] for x in game.items()])
    t = game.TRAIN
    w = train(load(k, origin, t), labels[:t])
    if not np.isfinite(w).all() or np.min(np.linalg.norm(w, axis=1)) <= 0:
        raise ValueError("Degenerate fit")
    path = frozen(k)
    data = w.astype("<f8").tobytes()
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Prior fit changed")
    if not path.exists():
        tmp = path.with_suffix(".writing")
        tmp.write_bytes(data)
        tmp.replace(path)
    w = np.fromfile(path, dtype="<f8").reshape(w.shape)
    ev.checked(k)
    cfg = config(k)
    test = load(k, origin, game.N)[t:]
    # 24 exhibits × omission/substitution × opposite questions × eight histories
    q = load(k, dest, ev.cases.N).reshape(24, 2, 2, 8, -1)[:, 1, :, :4]
    first = q[:12]
    x = (first[:, :, 3:4] - first[:, :, 1:3]).reshape(48, -1)
    local = fit.ridge(x, np.ones((48, 1)))[0]
    rows = {
        name: agreement(test, labels[t:], v) + search(q[12:] @ v)
        for name, v in zip(RULES, (*w, -w[0], local), strict=True)
    }
    c.save(
        marker(k),
        cfg,
        {"fit": checksum(path), "results": rows},
        lambda p: checked(k, p),
    )
    print("Verified game and tool transfer", k, rows, passed(rows), flush=True)


def report():
    if not game.READY.is_file():
        return []
    lines = [
        START
        + " [Test the signal from a hidden-row game on the decision to search](ACTIVATIONS.md#can-a-game-teach-when-to-stop-searching). The 120B teacher’s 24 branch replies at 2,048 tokens agreed with enumeration on 48 certain and 48 ambiguous cases. We kept only certainty. Each file gets a separate linear readout fitted to 48 matched differences. The student sees a table and a single probe result. Its generated answer is never used in this test.",
        "",
    ]
    scores = []
    for k in game.FILES:
        if marker(k).exists():
            results = checked(k)
            for rule in RULES:
                a, b, x, y, d, e = results[rule]
                status = ("yes" if passed(results) else "no") if rule == "game" else "—"
                scores.append(row(k, rule, a, b, f"{x:.4f}", f"{y:.4f}", d, e, status))
    if scores:
        lines.extend(
            [
                "Switch counts correct orderings on 64 pairs where the goal changed certainty. Boards counts wins on more than four of eight such pairs. Stable and Change show mean absolute score shifts over 32 unchanged pairs and 64 switching pairs. Complete counts exhibits where both records outrank either singleton in both question directions. Interaction counts positive interactions in both directions. Exhibits fits only the first twelve exhibits as a separate control. Only Game can pass.",
                "",
                "| File | Fit | Switch /64 | Boards /8 | Stable | Change | Complete /12 | Interaction /12 | Pass |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|",
                *scores,
                "",
            ]
        )
    return lines


def jobs():
    from campaign import Work

    yield from game.jobs()
    for k in game.FILES:
        yield Work(
            "game-certainty-transfer-" + k,
            marker(k),
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--game-transfer",
                k,
            ),
            tuple(s.marker(k) for s in inputs(k)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
