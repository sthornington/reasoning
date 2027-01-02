"""Play unchanged and edited rows on factorial states and independent skill panels."""

import math
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_factorial_fit as fit
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
h, n, D, p = fit.h, fit.n, fit.D, fit.p
q = fit.q
panel = fit.panel
ROOT = panel.ROOT / "replay"
RESET = "reset"
ORDER = (*fit.ARMS, RESET)
CUBES = "arithmetic"


def marker(group, s):
    if group == CUBES:
        if s not in panel.TEST:
            raise ValueError("Use new arithmetic cases")
    else:
        h.marker(group, s)
    return ROOT / group / (s + ".json")


def config(group, s):
    marker(group, s)
    fit.checked()
    if group == CUBES:
        panel.stage().checked(s)
        source = panel.stage().marker(s)
    else:
        h.checked(group, s)
        source = h.marker(group, s)
    return {
        "script": checksum(SCRIPT),
        "states": read(source)["digest"],
        "rows": read(fit.DONE)["digest"],
        "group": group,
        "form": s,
        "prior": checksum(h.SCRIPT),
    }


def source(group):
    return panel.stage() if group == CUBES else h.source(group)


def head(arm):
    return fit.head(fit.BASE if arm == RESET else arm)


def verify_examples(src, s, arm, block):
    vec = struct.Struct(f"<{n.D}f")
    row = struct.Struct(f"<{n.D + 1}f")
    coeff = list(row.iter_unpack(head(arm).read_bytes()[4:]))
    with src.checked(s)[0].open("rb") as data:
        for i in (13, 122, 255):
            data.seek((len(src.SITES) * i + src.DEPTHS.index(D)) * vec.size)
            x = vec.unpack(data.read(vec.size))
            norm = math.sqrt(math.fsum(v * v for v in x))
            vals = n.FLOATS.unpack_from(block, i * n.FLOATS.size)
            for w, y in zip(coeff, vals, strict=True):
                pred = (
                    math.fsum(v * u for v, u in zip(x, w[:-1], strict=True)) / norm
                    + w[-1]
                )
                if not math.isfinite(pred) or abs(y - pred) > 1.0e-8:
                    raise ValueError("Scalar projection disagrees")


def components(values):
    import numpy as np

    if values.ndim != 2 or len(values) % 16:
        raise ValueError("Expected full factor groups")
    cubes = values.reshape(-1, 16, values.shape[1])
    return (np.asarray(panel.SIGNS).T @ cubes) / 16


def verify_exchange(x, w, values, slopes):
    import numpy as np

    coeff = components(x)
    if not np.allclose(coeff @ w[:, :-1].T, slopes, atol=1.0e-9, rtol=0):
        raise ValueError("Action response does not match the activation")
    grid = x.reshape(-1, 16, n.D)
    y = values.reshape(-1, 16, n.K)
    for k in range(4):
        shift = (-2 * np.asarray(panel.SIGNS)[:, k, None]) * coeff[:, k, None, :]
        after = grid + shift
        expected = y - 2 * np.asarray(panel.SIGNS)[:, k, None] * slopes[:, k, None, :]
        if not np.allclose(
            after - shift, grid, atol=1.0e-10, rtol=0
        ) or not np.allclose(fit.f.m.predict(after, w), expected, atol=1.0e-8, rtol=0):
            raise ValueError("Failed activation intervention or restoration")


def compute(group, s):
    import numpy as np

    arithmetic = group == CUBES
    x = panel.states(s, D) if arithmetic else source(group).states(s, D)
    scores = []
    for arm in ORDER:
        raw = head(arm).read_bytes()
        if len(raw) != n.HEAD or struct.unpack_from("<i", raw)[0] != D - 1:
            raise ValueError("Unexpected size or depth")
        w = (
            np.frombuffer(raw, dtype="<f4", offset=4)
            .reshape(n.K, n.D + 1)
            .astype(float)
        )
        pred = fit.f.m.predict(x, w)
        if not np.isfinite(pred).all():
            raise ValueError("Invalid scores")
        if arithmetic and arm != RESET:
            verify_exchange(x, w, pred, components(pred))
        scores.append(pred.astype("<f8").tobytes())
    return b"".join(scores)


def replay(group, s, raw):
    src = source(group)
    count = len(src.requests(s))
    size = count * n.FLOATS.size
    if len(raw) != len(ORDER) * size or raw[:size] != raw[-size:]:
        raise ValueError("Wrong score count or failed restoration")
    former = (
        h.marker(group, s).with_suffix(".bin").read_bytes() if group != CUBES else None
    )
    results = {}
    for j, arm in enumerate(fit.ARMS):
        block = raw[j * size : (j + 1) * size]
        verify_examples(src, s, arm, block)
        if (
            former
            and arm in fit.POLICIES
            and block != h.r.block(former, fit.POLICIES[arm], h.KEYS)
        ):
            raise ValueError("Changed starting policy")
        values = list(n.FLOATS.iter_unpack(block))
        actions = [h.g.act(v) for v in values]
        cases = src.panel(s)
        results[arm] = (
            h.r.u.e.trial.play(cases, actions),
            (values if group == CUBES else None),
        )
    return results


@cache
def checked(group, s, file=None):
    dest = marker(group, s)
    sha = n.STORE.load(file or dest, config(group, s))
    path = dest.with_suffix(".bin")
    if sha != checksum(path):
        raise ValueError("Changed recorded decisions")
    return replay(group, s, path.read_bytes())


def run(group, s):
    dest = marker(group, s)
    if dest.exists():
        return checked(group, s)
    cfg = config(group, s)
    raw = compute(group, s)
    if raw != compute(group, s):
        raise ValueError("Inconsistent rerun")
    dest.parent.mkdir(exist_ok=True, parents=True)
    path = dest.with_suffix(".bin")
    path.write_bytes(raw)
    n.STORE.save(dest, cfg, checksum(path), lambda tmp: checked(group, s, tmp))
    print("Verified factorial policies", group, s, flush=True)


def jobs():
    capture = list(panel.jobs())
    yield from capture[:-1]
    yield fit.job()
    base = fit.job()
    for group in (CUBES, *h.ALL):
        for s in panel.TEST if group == CUBES else fit.a.TEST:
            dep = panel.stage().marker(s) if group == CUBES else h.marker(group, s)
            yield replace(
                base,
                key="portable-exit-factorial-" + group + "-" + s,
                marker=marker(group, s),
                command=(*base.command[:-1], SCRIPT.name, group, s),
                requires=(fit.DONE, dep),
            )
    yield capture[-1]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
