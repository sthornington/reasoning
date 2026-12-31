"""Fit and test diagnostic readouts without feeding any labels into generation."""

import sys
from pathlib import Path

import dense_selector_trial as trial
from binding_portable import checksum
from route_revision import report_identifiers
from width_study import read

cap, cases, c = trial.cap, trial.cases, trial.cap.source.c
SCRIPT = "dense_selector_probe.py"
PILOT = "pilot"
SITES = ("down", "residual")
RULES = ("direct", "product", "selector")
FEATURES = ("first", "second", "select", "relevant", "question", "verdict")


def readouts(features, width):
    import numpy as np

    if features.shape[1] != width + cap.d.DIM or not np.isfinite(features).all():
        raise ValueError("Unexpected state")
    return {SITES[0]: features[:, :width], SITES[1]: features[:, width:]}


def fit(x, y, train, test):
    import numpy as np

    if (
        len(y) != len(x)
        or np.any(train & test)
        or not train.any()
        or not test.any()
        or not np.all(abs(y) == 1)
    ):
        raise ValueError("Bad probe split")
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    v = x[train]
    kernel = v @ v.T
    penalty = 0.01 * (np.diag(kernel).mean() - kernel.mean())
    if not penalty > 0:
        raise ValueError("No variation")
    coeff = np.linalg.solve(kernel + penalty * np.eye(len(kernel)), y[train])
    result = x[test] @ v.T @ coeff
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite probe")
    return result


def pilot(k):
    import numpy as np

    cap.check(k)
    stage = cap.stage(k)
    width = read(stage.marker(k))["config"]["width"]
    x = (
        np.fromfile(stage.trace(k), dtype="<f4")
        .reshape(cap.N, -1)[: cap.PRIMARY]
        .astype(float)
    )
    qs = cap.cases.training()
    y = np.array(
        [
            [
                1 if q["step"] >= 0 else -1,
                1 if q["above"] else -1,
                1 if q["gold"] == "YES" else -1,
                1 if q["side"] > 0 else -1,
            ]
            for q in qs
        ]
    )
    identity = np.array([q["identity"] for q in qs])
    steps = np.array([abs(q["step"]) for q in qs])
    if not np.all(y[:, 0] * y[:, 1] == y[:, 2]):
        raise ValueError("Mismatched labels")
    results = []
    for site, state in readouts(x, width).items():
        for step in (1, 10):
            use = steps == step
            target = y[use]
            out = np.zeros_like(target, dtype=float)
            for item in range(8):
                test = identity[use] == item
                if test.sum() != 24:
                    raise ValueError("Expected every context for each omitted item")
                out[test] = fit(state[use], target, ~test, test)
            product = out[:, 0] * out[:, 1]
            results.append(
                [
                    site,
                    step,
                    *(out * target > 0).sum(axis=0).tolist(),
                    int((product * target[:, 2] > 0).sum()),
                ]
            )
    return results


def labels():
    return [
        [
            q["left"],
            q["right"],
            1 if q["early"] else -1,
            q["step"],
            1 if q["above"] else -1,
            1 if q["gold"] == "YES" else -1,
        ]
        for q in cases.cases()
    ]


def predict(k):
    import numpy as np

    _, width = trial.capture_record(k)
    stage = trial.capture().stage(k)
    raw = (
        np.fromfile(stage.trace(k), dtype="<f4")
        .reshape(trial.capture().N, -1)[: cases.N]
        .astype(float)
    )
    train = np.arange(cases.N) < cases.HALF
    y = np.array(labels())
    results = {}
    for site, x in readouts(raw, width).items():
        scores = fit(x, y, train, ~train)
        results[site] = np.sign(scores).astype(int).tolist()
    return results


def recombine(signs):
    left, right, choice, step, question, direct = signs
    selected = left if choice == 1 else right if choice == -1 else 0
    return direct, step * question, selected * question


def summarize(predictions):
    truth = labels()[cases.HALF :]
    if len(predictions) != len(truth) or any(
        len(r) != 6 or any(type(v) != int or v not in (-1, 0, 1) for v in r)
        for r in predictions
    ):
        raise ValueError("Unexpected probe predictions")
    correct = [set() for _ in range(9)]
    for i, (out, target) in enumerate(zip(predictions, truth, strict=True), cases.HALF):
        for j, (x, y) in enumerate(
            zip((*out, *recombine(out)), (*target, *([target[-1]] * 3)), strict=True)
        ):
            if x == y:
                correct[j].add(i)
    return [len(v) for v in correct[:6]], [
        (len(v), len(cases.pairs(v, 1, True)), len(cases.pairs(v, 1, False)))
        for v in correct[6:]
    ]


def marker(k):
    if k not in (*trial.FILES, PILOT):
        raise ValueError("Unknown probe")
    return cases.ROOT / ("probe-" + k + ".json")


def config(k):
    records = (
        [cap.stage(name).marker(name) for name in trial.FILES]
        if k == PILOT
        else [trial.capture().stage(k).marker(k)]
    )
    return {
        "study": checksum(Path(__file__)),
        "source": checksum(Path(trial.__file__)),
        "inputs": read(cases.READY)["digest"],
        "states": [read(p)["digest"] for p in records],
        "file": k,
    }


def checked(k, path=None):
    data = c.load(path or marker(k), config(k))
    if k == PILOT:
        if set(data) != set(trial.FILES):
            raise ValueError("Incomplete layouts")
        for rows in data.values():
            if [(r[0], r[1]) for r in rows] != [
                (s, d) for s in SITES for d in (1, 10)
            ] or any(
                len(r) != 7 or any(not 0 <= x <= 192 for x in r[2:]) for r in rows
            ):
                raise ValueError("Bad exploratory probe counts")
    else:
        if set(data) != set(SITES):
            raise ValueError("Missing sites")
        for v in data.values():
            summarize(v)
    return data


def run(k):
    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    data = {name: pilot(name) for name in trial.FILES} if k == PILOT else predict(k)
    c.save(marker(k), cfg, data, lambda p: checked(k, p))
    print("Verified activation probes", k, flush=True)


def jobs():
    from campaign import Work

    batch = list(trial.jobs())
    yield batch[0]
    for k in (PILOT, *trial.FILES):
        if k != PILOT:
            yield batch[1 + trial.FILES.index(k)]
        requires = (
            [cap.stage(name).marker(name) for name in trial.FILES]
            if k == PILOT
            else [trial.capture().stage(k).marker(k)]
        )
        yield Work(
            "selector-probe-" + k,
            marker(k),
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--selector-probe",
                k,
            ),
            (cases.READY, *requires),
        )
    yield from batch[4:]


if __name__ == "__main__":
    with report_identifiers():
        run(sys.argv[1])
