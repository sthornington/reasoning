"""Ask whether learning the missing coordinates also predicts paired changes."""

import math
from pathlib import Path
from statistics import fmean

import dense_stream_export as p
from binding_portable import checksum
from followups import row
from width_study import read

plan, c = p.plan, p.c
DONE = p.ROOT / "reconstruction.json"
GROUPS = (11, 4)
STATE, TRUE, SHAM = MODES = ("states", "paired", "artificial")
PILOT = 24
START = "**Can a good reconstruction miss the change in the question?**"


def cfg():
    return {
        "driver": checksum(Path(__file__)),
        "plan": plan.config(),
        "export": read(p.DONE)["digest"],
        "selection": read(plan.PLAN)["digest"],
    }


def artificial(x):
    import numpy as np

    if len(x) != 512:
        raise ValueError("Expected four equally sized fit groups")
    return np.vstack([v for g in np.split(x, 4) for v in (g[::2], g[1::2])])


def stack(x, y, mode):
    import numpy as np

    if mode not in MODES or len(x) != 512 or len(y) != 512:
        raise ValueError("Unexpected sample")

    def design(data):
        parts = plan.codes.views(data)
        if mode == SHAM:
            parts[4:] = plan.codes.views(artificial(data))[4:]
        return parts[:4] if mode == STATE else parts

    a, b = [], []
    for lhs, rhs in zip(design(x), design(y), strict=True):
        norm = np.sqrt(np.einsum("ij,ij", lhs, lhs))
        if not 0 < norm < math.inf:
            raise ValueError("Empty design")
        a.append(lhs / norm)
        b.append(rhs / norm)
    return np.vstack(a), np.vstack(b)


def solve(x, y, check):
    import numpy as np

    gram = x @ x.T
    penalty = 0.01 * float(gram.trace()) / len(gram)
    gram.flat[:: len(gram) + 1] += penalty
    return (check @ x.T) @ np.linalg.solve(gram, y)


def recovered(y, prediction):
    import numpy as np

    if y.shape != prediction.shape or len(y) != 256:
        raise ValueError("Unequal validation samples")
    values = []
    for truth, error in zip(
        plan.codes.views(y), plan.codes.views(prediction - y), strict=True
    ):
        mass = float(np.einsum("ij,ij", truth, truth))
        if not mass > 0:
            raise ValueError("Empty validation target")
        values.append(1 - float(np.einsum("ij,ij", error, error)) / mass)
    return values


def measure(raw, gain, eps, j):
    masked = plan.reads(raw, gain, eps, j)
    x = p.keep(masked, 1, j)
    y = plan.reads(raw, gain, eps)[:, j * plan.CUT : (j + 1) * plan.CUT]
    return {
        m: recovered(y[512:], solve(*stack(x[:512], y[:512], m), x[512:]))
        for m in MODES
    }


def summarize(data):
    if set(data) != {str(i) for i in GROUPS}:
        raise ValueError("Changed slice")
    result = {}
    for label, sites in data.items():
        if len(sites) != 52 or any(set(v) != set(MODES) for v in sites):
            raise ValueError("Missing norm read")
        if any(
            len(cost) != 8 or not all(math.isfinite(a) and a <= 1 for a in cost)
            for v in sites
            for cost in v.values()
        ):
            raise ValueError("Invalid held-out energy")
        result[label] = {
            m: [fmean(item[m][i] for item in sites) for i in range(8)] for m in MODES
        }
    passed = all(
        v[TRUE][j] > max(v[STATE][j], v[SHAM][j])
        for v in result.values()
        for j in range(4, 8)
    )
    return result, passed


def checked(path=DONE):
    data = c.load(path, cfg())
    summarize(data)
    return data


def run():
    import numpy as np

    import bit_tensors as bt

    if DONE.is_file():
        return checked()
    config = cfg()
    c.checked()
    c.verify_source()
    if [plan.checked()["selected"][k] for k in (plan.PAIR, plan.RANDOM)] != list(
        GROUPS
    ):
        raise ValueError("Wrong physical groups")
    cache = np.memmap(c.BINARY, mode="r", dtype="<f4", shape=(768, c.trace.STRIDE // 4))
    q = bt.library().GGUFReader(str(c.BASE))
    eps = float(q.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    data = {str(j): [] for j in GROUPS}
    for i, g in enumerate(plan.gains(q)):
        for j in GROUPS:
            result = measure(cache[:, i * plan.FULL : (i + 1) * plan.FULL], g, eps, j)
            data[str(j)].append(result)
            if i == PILOT:
                print(
                    "Block 12",
                    j,
                    result[STATE][0],
                    result[STATE][4],
                    result[STATE][7],
                    flush=True,
                )
        if (i + 1) % 13 == 0:
            print("Sites", i + 1, flush=True)
    c.save(DONE, config, data, checked)
    print("Passed", summarize(data)[1], flush=True)


def report():
    if not DONE.is_file():
        return []
    data = checked()
    table, passed = summarize(data)
    rows = []
    for j in GROUPS:
        key = str(j)
        for label, values in (("mean", table[key]), ("FFN 12", data[key][PILOT])):
            for mode in MODES:
                rows.append(
                    row(
                        j,
                        label,
                        "artificial" if mode == SHAM else mode,
                        *(f"{100 * x:.2f}" for x in values[mode]),
                    )
                )
    return [
        START
        + " [Fit the lost coordinates from surviving inputs](ACTIVATIONS.md#does-reconstructing-a-missing-state-recover-a-change-of-premise). Each entry is 100 times one minus relative squared error on 256 check histories. Higher is better. The first four columns measure ordinary states and the next four measure changes. Mean weights 52 normalization sites equally. The pilot read is included in the mean. The paired fit "
        + ("passed" if passed else "failed")
        + " its comparison against ordinary states and artificial pairs across all eight change tests.",
        "",
        "| Group | Read | Training | Prompt | Half | End | Tool | Prompt change | Half change | End change | Tool change |",
        "|---:|---|---|" + "---:|" * 8,
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    yield Work(
        "stream-reconstruct",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--stream-reconstruct"),
        (p.DONE, plan.PLAN, c.SEEN),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
