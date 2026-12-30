"""Check the frozen layers on both layouts and export their actual Q3_K changes."""

import sys
from contextlib import contextmanager
from pathlib import Path

import dense_offset_map as m
from binding_portable import checksum
from width_study import read

C, L, f, e, p, q = m.C, m.L, m.f, m.e, m.p, m.q
ROOT = m.ROOT / "exports"
CHOSEN, WEAK, CYCLE, REVERSE = ARMS = ("chosen", "weak", "cycle", "reverse")
BF, FP = PRECISIONS = ("bf16", "fp32")


def marker(k):
    return ROOT / f.marker(k).name


def path(k, arm):
    if arm not in ARMS:
        raise ValueError("Unknown layer change")
    return marker(k).with_name(k + "-" + arm + ".gguf")


def config(k):
    return {
        "driver": checksum(Path(__file__)),
        "map": checksum(Path(m.__file__)),
        "frozen": read(m.DONE)["digest"],
        "earlier": read(m.d.marker(k))["digest"],
        "export": read(e.marker(k))["digest"],
        "inputs": e.config(k),
    }


def source(arm):
    if arm not in ARMS:
        raise ValueError("Unknown intervention")
    return L if arm == REVERSE else C


def layer(sites, arm):
    high, low = sites
    if high == low or not 0 <= min(sites) <= max(sites) < f.N:
        raise ValueError("Wrong layer selection")
    return low if arm == WEAK else high


def blend(a, b, ids, arm):
    """Swap the projection gains, or cycle the differences within each row."""
    import torch

    if (
        a.shape != b.shape
        or a.ndim != 2
        or len(ids) < 2
        or ids != sorted(set(ids))
        or min(ids) < 0
        or max(ids) >= a.shape[1]
        or any(not torch.all((x - 1).abs() <= f.LIMIT + 1e-6) for x in (a, b))
    ):
        raise ValueError("Invalid gain table")
    others = [j for j in range(a.shape[1]) if j not in ids]
    if any(not torch.all(x[:, others] == 1) for x in (a, b)):
        raise ValueError("Changes outside shared channels")
    if arm == CYCLE:
        delta = b[:, ids] - a[:, ids]
        moved = delta.roll(len(ids) // 2, 1)
        if torch.equal(delta, moved) or not torch.equal(
            moved.sort().values, delta.sort().values
        ):
            raise ValueError("Rotation control did not preserve changes")
        result = a.clone()
        result[:, ids] += moved
        return result
    return a if source(arm) == L else b


@contextmanager
def precision(model, fmt):
    import torch

    if fmt not in PRECISIONS:
        raise ValueError("Unknown precision")
    promoted = []
    try:
        if fmt == FP:
            for parameter in model.parameters():
                if parameter.dtype == torch.bfloat16:
                    promoted.append(parameter)
                    parameter.data = parameter.data.float()
                elif parameter.dtype != torch.float32:
                    raise ValueError("Unsupported parameter precision")
        yield
    finally:
        for parameter in promoted:
            parameter.data = parameter.data.bfloat16()


def compare_bytes(before, after, field, ids):
    """Compare the entire file with the starting scales, including padding."""
    import numpy as np

    x, y = before.data, after.data
    start = field.data_offset
    end = start + field.n_bytes
    a, b = [u[start:end].reshape(f.H, f.B, 110) for u in (x, y)]
    unchanged = [j for j in range(f.B) if j not in ids]
    if not (
        np.array_equal(x[:start], y[:start])
        and np.array_equal(x[end:], y[end:])
        and np.array_equal(a[..., :108], b[..., :108])
        and np.array_equal(a[:, unchanged], b[:, unchanged])
    ):
        raise ValueError("Bytes changed outside the intended fields")
    return int(np.count_nonzero(np.any(a[..., 108:] != b[..., 108:], axis=2)))


def changes(probes):
    def shift(arm):
        return (
            m.metrics(probes[arm])[4] - m.metrics(probes[L if arm == REVERSE else C])[4]
        )

    return {arm: shift(arm) for arm in (L, *ARMS)}


def passed(probes):
    diff = [changes(probes[fmt]) for fmt in PRECISIONS]
    return all(
        z[L] > 0 and z[CHOSEN] > max(abs(z[WEAK]), abs(z[CYCLE])) and z[REVERSE] < 0
        for z in diff
    )


def records(k, file=None, verify=False):
    data = m.c.load(file or marker(k), config(k))
    sites = read(m.DONE)["data"]["sites"]
    if (
        set(data["files"]) != set(ARMS)
        or set(data["probes"]) != set(PRECISIONS)
        or len({x["sha256"] for x in data["files"].values()}) != len(ARMS)
    ):
        raise ValueError("Incomplete inventory")
    common = f.groups()[k]
    for arm, info in data["files"].items():
        j = layer(sites, arm)
        if (
            not 0 < info["fields"] <= len(common[j]) * f.H
            or info["layer"] != j
            or path(k, arm).stat().st_size != p.SIZE
            or verify
            and checksum(path(k, arm)) != info["sha256"]
        ):
            raise ValueError("Damaged physical change")
    for scores in data["probes"].values():
        if set(scores) != {C, L, *ARMS}:
            raise ValueError("Missing control")
        for probes in scores.values():
            m.validate(probes, f.CHECKS)
    return data


def main(k):
    import torch

    if marker(k).exists():
        return records(k, verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(k)
    sites = m.records()["sites"]
    prior = m.d.records(k)["probes"][e.OWN]
    for layout in f.CUTS:
        f.checked(layout)
    gg, engine = f.d.load_parent()
    fingerprint = q.m.base.fingerprint(engine.model)
    batches = m.prepare(engine, False, read(m.DONE)["config"]["lessons"])
    books = {s: m.book(gg, k, s) for s in f.CUTS}
    bare = q.m.base.decode(gg, p.paths(k)[0], p.verify(k)["model"])
    pieces = {j: f.pieces(bare[f.layer_name(j)]) for j in sites}
    mapped = e.interventions(k)
    gains = {s: mapped[e.OWN if s == k else e.MOVED] for s in f.CUTS}
    common = f.groups()[k]
    probes = {fmt: {} for fmt in PRECISIONS}
    files, weights = {}, {}

    def measure():
        return m.d.collect(engine, batches, m.TOKENS)

    for arm in ARMS:
        s, j = source(arm), layer(sites, arm)
        target = gains[s].clone()
        target[j] = blend(gains[C][j], gains[L][j], common[j], arm)
        weights[arm] = f.matrix(*pieces[j], target[j].cuda(), torch.bfloat16)
        info = e.write_file(gg, k, path(k, arm), target)
        original = e.path(k, e.OWN if k == s else e.MOVED)
        before, after = (gg.GGUFReader(str(x)) for x in (original, path(k, arm)))
        fields = compare_bytes(before, after, books[s][f.layer_name(j)], common[j])
        files[arm] = {"sha256": info["sha256"], "fields": fields, "layer": j}
        del before, after
        print("Verified single layer bytes", k, arm, fields, flush=True)
    for s in f.CUTS:
        with torch.no_grad(), m.r.trade.b.f.apply(engine, books[s], [], sites=[]):
            for j in sites:
                actual = q.core.layers_of(engine)[j].mlp.down_proj.weight
                if not torch.equal(
                    actual, f.matrix(*pieces[j], gains[s][j].cuda(), actual.dtype)
                ):
                    raise ValueError("Incorrect source scale fields")
            for fmt in PRECISIONS:
                with precision(engine.model, fmt):
                    scores = probes[fmt]
                    scores[s] = measure()
                    if s == k and fmt == BF and scores[s] != prior:
                        raise ValueError("Earlier verdicts changed")
                    for arm in ARMS:
                        if source(arm) != s:
                            continue
                        j = layer(sites, arm)
                        down = q.core.layers_of(engine)[j].mlp.down_proj
                        scores[arm] = m.substitute(
                            down, weights[arm].to(down.weight), measure
                        )
                        if measure() != scores[s]:
                            raise ValueError("Activation rollback failed")
                        print("Probe", k, fmt, arm, m.metrics(scores[arm]), flush=True)
            if measure() != probes[BF][s]:
                raise ValueError("Precision rollback failed")
    for arm in (*ARMS, C, L):
        book = (
            books[arm]
            if arm in f.CUTS
            else q.m.base.decode(gg, path(k, arm), files[arm]["sha256"])
        )
        with torch.no_grad(), m.r.trade.b.f.apply(engine, book, [], sites=[]):
            if measure() != probes[BF][arm]:
                raise ValueError("Reload changed the intervention")
        print("Verified reload", k, arm, flush=True)
    if fingerprint != q.m.base.fingerprint(engine.model) or config(k) != cfg:
        raise ValueError("Parent or source changed")
    m.c.save(
        marker(k),
        cfg,
        {"files": files, "probes": probes},
        lambda tmp: records(k, tmp, True),
    )
    print("Tested preference prediction", k, passed(probes), flush=True)


def job(k):
    from campaign import Work

    return Work(
        "offset-layers-" + k,
        marker(k),
        ("./torch-run", "dense_offset_cut.py", k),
        (m.DONE, m.d.marker(k), e.marker(k)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main(*sys.argv[1:])
