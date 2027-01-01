"""Test reciprocal effects and resample whole matched questions and evidence subjects."""

import math
from pathlib import Path
from statistics import mean

import dense_scale_splice_native as capture
from binding_portable import checksum
from width_study import read

d, j, z = capture.d, capture.j, capture.z
prior = d.prior
s = d.s
SCRIPT = Path(__file__)
READY = capture.ROOT / "contrasts.json"
PANELS = ("original", "replication")
ARMS = capture.ORDER[1:-1]
SEED = 943156
DRAWS = 4000


def config():
    return {
        "driver": checksum(SCRIPT),
        "replays": {m: read(capture.marker(m))["digest"] for m in capture.ORDER},
        "reference": read(prior.READY)["digest"],
        "metric": checksum(prior.SCRIPT),
    }


def checked(file=READY):
    doc = j.c.load(file, config())
    if set(doc) != set(PANELS):
        raise ValueError("Incomplete panels")
    for label, v in doc.items():
        if set(v["errors"]) != set(ARMS) or set(v["ranges"]) != {
            str(n) for n in s.CUTS
        }:
            raise ValueError("Missing comparisons")
        for m, values in v["errors"].items():
            if (
                len(values) != 20
                or any(not 0 <= x < math.inf for x in values)
                or not 0 <= v["early"][m] < math.inf
            ):
                raise ValueError("Nonfinite effect")
        if any(
            len(bands) != 3 or any(not -math.inf < a <= b < math.inf for a, b in bands)
            for bands in v["ranges"].values()
        ):
            raise ValueError("Invalid intervals")
        if label == "replication" and (
            set(v["tokens"]) != set(capture.ORDER[:-1])
            or any(
                len(xs) != 4
                or any(
                    not 0 <= x <= limit
                    for x, limit in zip(xs, (48, 24, 48, 24), strict=True)
                )
                for xs in v["tokens"].values()
            )
        ):
            raise ValueError("Incomplete first-token diagnostic")
    return doc


def outcomes(rows, targets):
    if len(rows) != len(targets) or len(rows) != 96:
        raise ValueError("Wrong replication panel")
    correct = [r[8] == t for r, t in zip(rows, targets, strict=True)]
    result = []
    for k in (0, 48):
        result.extend(
            [
                sum(correct[k : k + 48]),
                sum(correct[i] and correct[i + 1] for i in range(k, k + 48, 2)),
            ]
        )
    return result


def terms(actual, base):
    import numpy as np

    def paired(x):
        return np.sum(x.reshape(24, -1) ** 2, axis=1)

    items = []
    for _, _, _, x, y in s.linear.views((actual - base)[:, :, None], base):
        items.append((paired(x), paired(y)))
    return np.stack([np.stack(row) for row in items])


def count_draws(original, seed=SEED, draws=DRAWS):
    import numpy as np

    rng = np.random.default_rng(seed)

    def counts(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=draws)

    q = counts(24)
    evidence = counts(12).repeat(2, axis=1) if original else counts(24)
    return q, evidence


def ratios(parts, draws):
    import numpy as np

    arrays = []
    for cells, counts in zip((parts[:10], parts[10:]), draws, strict=True):
        numerator, denominator = [counts @ cells[:, k].T for k in (0, 1)]
        if (denominator <= 0).any():
            raise ValueError("Missing paired reference")
        arrays.append(numerator / denominator)
    return np.concatenate(arrays, axis=1)


def score(xs):
    return mean(s.linear.profile(xs))


def contrast(values, n):
    joint, carry, restore, inject = (
        values[k + str(n)] for k in ("joint", "carry", "restore", "inject")
    )
    repair = carry - restore
    harm = inject - joint
    return repair, harm, repair - harm


def bands(totals, n):
    import numpy as np

    return [np.quantile(xs, [0.025, 0.975]).tolist() for xs in contrast(totals, n)]


def run():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked()
    cfg = config()
    d.checked(verify=True)
    archived = prior.checked()["errors"]
    gg = bit_tensors.library()
    _, ref, paths = capture.deployment("padded")
    z.r.t.a.verify(ref, paths)
    gain, eps = s.normalization(gg.GGUFReader(str(paths[0])))
    controls = {m: capture.checked(m, verify=True) for m in capture.ORDER}
    tokens = {
        m: outcomes(doc["rows"][96:], capture.panel.frozen()["targets"])
        for m, doc in controls.items()
        if m != "reopen"
    }

    def read_states(m, i):
        raw = np.memmap(
            capture.marker(m).with_suffix(".bin"),
            dtype="<f4",
            mode="r",
            shape=(192, 3, 6, s.f.W),
        )
        current = raw[i * 96 : (i + 1) * 96]
        early = current[:, 1].astype(float)
        normalized = (
            prior.normalized(current[:, 2], gain, eps)
            .reshape(2, 48, 6, s.f.W)
            .transpose(0, 2, 1, 3)
        )
        return early, normalized

    result = {}
    for i, name in enumerate(PANELS):
        initial, parent = read_states("padded", i)
        draws = count_draws(i == 0, SEED + i)
        unit = (np.ones((1, 24)),) * 2
        early, errors, totals = {}, {}, {}
        for m in ARMS:
            first, actual = read_states(m, i)
            early[m] = float(
                np.mean(
                    np.sum((first - initial) ** 2, axis=(0, 2))
                    / np.sum(initial**2, axis=(0, 2))
                )
            )
            values = errors[m] = prior.differences(actual, parent)
            if (
                i == 0
                and m in archived
                and not np.allclose(values, archived[m], rtol=1e-10, atol=1e-12)
            ):
                raise ValueError("Archived scores changed")
            parts = terms(actual, parent)
            np.testing.assert_allclose(
                values, ratios(parts, unit)[0], rtol=1e-10, atol=1e-12
            )
            totals[m] = sum(s.linear.profile(ratios(parts, draws).T)) / 4
        if any(early[m] != early[donor] for m, (donor, _) in d.SOURCES.items()):
            raise ValueError("Unexpected donor effect")
        result[name] = {
            "errors": errors,
            "early": early,
            "ranges": {str(n): bands(totals, n) for n in s.CUTS},
        }
        if i:
            result[name]["tokens"] = tokens
        print(
            "Measured",
            name,
            {k: round(score(v), 6) for k, v in errors.items()},
            flush=True,
        )
    j.c.save(READY, cfg, result, checked)


def job():
    from campaign import Work

    return Work(
        "splice-eval",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--splice-eval"),
        tuple(capture.marker(m) for m in capture.ORDER),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
