"""Compare predictions with normalized inputs measured after all upstream edits."""

import math
from pathlib import Path
from statistics import mean

import dense_scale_carry_native as native
from binding_portable import checksum
from width_study import read

s, pack, j = native.s, native.pack, native.j
linear = s.linear
SCRIPT = Path(__file__)
READY = native.ROOT / "errors.json"


def config():
    return {
        "driver": checksum(SCRIPT),
        "estimate": read(s.TEST)["digest"],
        "captures": {m: read(native.marker(m))["digest"] for m in native.ORDER},
    }


def checked(file=READY):
    data = j.c.load(file, config())
    if (
        set(data["errors"]) != set(s.ALL)
        or data["restore"] != 0
        or any(
            len(cells) != 20 or any(not 0 <= x < math.inf for x in cells)
            for cells in data["errors"].values()
        )
    ):
        raise ValueError("Invalid measured effects")
    return data


def normalized(values, gain, eps):
    import numpy as np

    x = values.astype(float)
    y = x * gain / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite attention input")
    return y


def differences(a, b):
    import numpy as np

    scores = []
    for _, _, _, x, y in linear.views((a - b)[:, :, None], b):
        denom = float(np.sum(y * y))
        if not 0 < denom < math.inf:
            raise ValueError("Missing reference")
        scores.append(float(np.sum(x * x)) / denom)
    return scores


def run():
    import bit_tensors

    if READY.exists():
        return checked()
    config0 = config()
    pack.checked(verify=True)
    s.tested()
    _, ref, paths = native.deployment("padded")
    s.z.r.t.a.verify(ref, paths)
    gg = bit_tensors.library()
    gain, eps = s.normalization(gg.GGUFReader(str(paths[0])))

    def state(m):
        native.checked(m, verify=True)
        x = s.boundary(native.marker(m).with_suffix(".bin"), s.z.HELD)
        return normalized(x, gain, eps).reshape(2, 48, 6, s.f.W).transpose(0, 2, 1, 3)

    base = state("padded")
    values = {m: differences(state(m), base) for m in native.ORDER[1:-1]}
    restored = max(differences(state("reopen"), base))
    j.c.save(READY, config0, {"errors": values, "restore": restored}, checked)
    print(
        "Verified measured effects",
        {m: round(mean(linear.profile(v)), 6) for m, v in values.items()},
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "carry-eval",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--carry-eval"),
        tuple(native.marker(m) for m in native.ORDER),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
