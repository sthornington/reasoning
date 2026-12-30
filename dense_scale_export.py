"""Relocate learned Q3_K scales by original channel identity and verify reloads."""

import math
import shutil
import sys
from pathlib import Path

import dense_scale_train as fit
from binding_portable import checksum
from width_study import read

c, p, q, r = fit.c, fit.p, fit.q, fit.r
OWN, MOVED, ROTATED = ARMS = ("own", "moved", "cycled")
ROOT = fit.ROOT / "files"


def marker(k):
    return ROOT / fit.marker(k).name


def path(k, arm):
    if arm not in ARMS:
        raise ValueError("Invalid transfer")
    return marker(k).with_name(k + "-" + arm + ".gguf")


def config(k):
    marker(k)
    return {
        "script": checksum(Path(__file__)),
        "solver": checksum(Path(fit.__file__)),
        "mapping": fit.groups(),
        "target": k,
        "fits": {name: read(fit.marker(name))["digest"] for name in fit.CUTS},
        "parameters": p.PARAMS,
        "bytes": p.SIZE,
    }


def move(gains, src, dest, cycle=False):
    import torch

    if (
        gains.ndim != 3
        or len(gains) != len(src)
        or not torch.isfinite(gains).all()
        or (gains - 1).abs().max() > fit.LIMIT + 1e-6
    ):
        raise ValueError("Bad scale field")
    out = torch.ones_like(gains)
    for layer, (a, b) in enumerate(zip(src, dest, strict=True)):
        if (
            len(a) != len(b)
            or len(a) < 2
            or any(
                ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= gains.shape[-1]
                for ids in (a, b)
            )
        ):
            raise ValueError("Invalid group alignment")
        values = gains[layer][:, a]
        if cycle:
            values = values.roll(len(a) // 2, 1)
        out[layer][:, b] = values
    return out


def interventions(k):
    import torch

    mapping = fit.groups()
    (donor,) = [name for name in fit.CUTS if name != k]
    prior = {
        key: torch.load(fit.storage(key), map_location="cpu", weights_only=True)
        for key in fit.CUTS
    }
    for source, field in prior.items():
        if (
            field.dtype != torch.float32
            or field.shape != (fit.N, fit.H, fit.B)
            or not torch.equal(field, move(field, mapping[source], mapping[source]))
        ):
            raise ValueError("Unshared edits found")
    moved = move(prior[donor], mapping[donor], mapping[k])
    control = move(prior[donor], mapping[donor], mapping[k], True)
    if (
        torch.equal(moved, control)
        or not torch.equal(moved.sort().values, control.sort().values)
        or not torch.equal(move(moved, mapping[k], mapping[donor]), prior[donor])
    ):
        raise ValueError("Mismatched transfer or inverse")
    return {OWN: prior[k], MOVED: moved, ROTATED: control}


def export(gg, k, arm, gains):
    return write_file(gg, k, path(k, arm), gains)


def write_file(gg, k, dest, gains):
    import numpy as np

    from packed_gain import replace_scales

    source = p.paths(k)[0]
    tmp = dest.with_suffix(".partial")
    before = gg.GGUFReader(str(source))
    targets = {fit.layer_name(j): j for j in range(fit.N)}
    shutil.copyfile(source, tmp)
    with tmp.open("r+b") as out:
        for tensor in before.tensors:
            if tensor.name in targets:
                if tensor.tensor_type.name != "Q3_K":
                    raise ValueError("Wrong packing")
                gain = gains[targets[tensor.name]].numpy()
                out.seek(tensor.data_offset)
                out.write(replace_scales(tensor.data, gain))
    after = gg.GGUFReader(str(tmp))
    if (
        tmp.stat().st_size != p.SIZE
        or sum(int(t.n_elements) for t in after.tensors) != p.PARAMS
    ):
        raise ValueError("File size changed")
    cursor = 0
    counts = []
    for older, newer in zip(before.tensors, after.tensors, strict=True):
        if (
            newer.name != older.name
            or newer.data_offset != older.data_offset
            or older.n_bytes != newer.n_bytes
        ):
            raise ValueError("Tensor layout changed")
        if older.name not in targets:
            continue
        start = older.data_offset
        if start < cursor or not np.array_equal(
            before.data[cursor:start], after.data[cursor:start]
        ):
            raise ValueError("Unrelated bytes changed")
        cursor = start + older.n_bytes
        original = older.data.reshape(fit.H, fit.B, 110)
        actual = newer.data.reshape(fit.H, fit.B, 110)
        if not np.array_equal(original[:, :, :108], actual[:, :, :108]):
            raise ValueError("Quantization codes changed")
        a, b = [
            x[:, :, 108:].view("<f2").reshape(fit.H, fit.B) for x in (original, actual)
        ]
        gain = gains[targets[older.name]].numpy()
        expected = (a.astype(np.float32) * gain).astype("<f2")
        if b.tobytes() != expected.tobytes() or not np.isfinite(b).all():
            raise ValueError("Stored scale mismatch")
        counts.append(int(np.count_nonzero(a != b)))
    if len(counts) != fit.N or not np.array_equal(
        before.data[cursor:], after.data[cursor:]
    ):
        raise ValueError("Incomplete scale check")
    sha = checksum(tmp)
    if dest.exists() and checksum(dest) != sha:
        raise ValueError("Destination already holds a different edit")
    tmp.replace(dest)
    return {"sha256": sha, "changed": sum(counts)}


def validate(data):
    files = data["files"]
    if (
        set(files) != set(ARMS)
        or len({item["sha256"] for item in files.values()}) != len(ARMS)
        or not all(0 < item["changed"] <= 549 * fit.H for item in files.values())
    ):
        raise ValueError("Invalid scale inventory")
    fit.verify_scores(data["bare"])
    for file in files.values():
        fit.verify_scores(file["probe"])
        if (
            not math.isfinite(file["gain_rms"])
            or not 0 < file["gain_rms"] <= fit.LIMIT + 1e-6
        ):
            raise ValueError("Scale magnitude")
    if abs(files[MOVED]["gain_rms"] - files[ROTATED]["gain_rms"]) > 1e-10:
        raise ValueError("Unmatched displacement")


def records(k, file=None, verify=False):
    data = c.load(file or marker(k), config(k))
    validate(data)
    for arm, rec in data["files"].items():
        model = path(k, arm)
        if (
            model.stat().st_size != p.SIZE
            or verify
            and checksum(model) != rec["sha256"]
        ):
            raise ValueError("Changed file")
    return data


def main(k):
    import torch

    if marker(k).exists():
        return records(k, verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(k)
    originals = {name: fit.checked(name) for name in fit.CUTS}
    edits = interventions(k)
    gg, engine = fit.d.load_parent()
    fp = q.m.base.fingerprint(engine.model)
    (held,) = fit.prepare(gg, engine, [fit.lessons()[1]])
    base = q.m.base.decode(gg, p.paths(k)[0], p.verify(k)["model"])
    files = {}
    with torch.no_grad(), r.trade.b.f.apply(engine, base, [], sites=[]):
        prior = fit.evaluate(engine, held)
        if prior != originals[k]["start"]:
            raise ValueError("Bare output changed")
        matrices = fit.decode(engine, base)
        for arm, field in edits.items():
            with fit.intervention(engine, matrices, field.cuda()):
                probe = fit.evaluate(engine, held)
            if arm == OWN and probe != originals[k]["end"]:
                raise ValueError("Different learned response")
            if fit.evaluate(engine, held) != prior:
                raise ValueError("Failed intervention rollback")
            files[arm] = {
                **export(gg, k, arm, field),
                "probe": probe,
                "gain_rms": float((field.double() - 1).square().mean().sqrt()),
            }
        del matrices
    for arm, rec in files.items():
        book = q.m.base.decode(gg, path(k, arm), rec["sha256"])
        with torch.no_grad(), r.trade.b.f.apply(engine, book, [], sites=[]):
            if fit.evaluate(engine, held) != rec["probe"]:
                raise ValueError("Intervention did not reproduce after reload")
        print("Verified packed edit", k, arm, rec["changed"], flush=True)
    with torch.no_grad(), r.trade.b.f.apply(engine, base, [], sites=[]):
        if fit.evaluate(engine, held) != prior:
            raise ValueError("Reopening changed the base model")
    if fp != q.m.base.fingerprint(engine.model) or config(k) != cfg:
        raise ValueError("Wider model or inputs changed")
    p.verify(k)
    c.save(
        marker(k),
        cfg,
        {"files": files, "bare": prior},
        lambda dest: records(k, dest, True),
    )


def job(k):
    from campaign import Work

    return Work(
        "common-scale-export-" + k,
        marker(k),
        ("./torch-run", "dense_scale_export.py", k),
        tuple(map(fit.marker, fit.CUTS)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main(*sys.argv[1:])
