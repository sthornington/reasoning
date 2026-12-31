"""Move the same independently frozen reasoning adapter through a frozen residual projection."""

from pathlib import Path

import dense_blend_draw as d
import dense_value_files as source
from binding_portable import checksum
from rule_vote_rank import save_adapter
from width_study import read

c, b, p, pack = d.c, d.b, d.p, d.t.pack
WIDE, NARROW = WIDTHS = (d.PARENT, b.DRIFT)
JOINT, EARLY, LAST, RESTORE = ARMS = ("joint", "early", "last", "restore")
ROOT = d.ROOT / "adapter"
DONE = ROOT / "identities.json"
SCRIPT = Path(__file__)


def key(w, m):
    if w not in WIDTHS or m not in ARMS:
        raise ValueError("Unrecognized factor exchange")
    return w + "-" + m


def config():
    return {
        "code": checksum(SCRIPT),
        "projection": pack.config(NARROW),
        "base": read(d.FROZEN)["digest"],
        "joint": read(source.FROZEN)["digest"],
        "evaluation": read(d.SEAL)["digest"],
    }


def files(w, m):
    model, adapter = d.deploy(d.KEY, w)[1]
    label = key(w, m)
    if m == RESTORE:
        return model, adapter
    return model, ROOT / (label + ".gguf")


def spec(w, m):
    base = d.frozen()[d.KEY + "-" + w]
    width = p.FULL if w == WIDE else p.WIDTH
    extra = 28 * (8448 + width) if m in (JOINT, LAST) else 0
    return base, width, extra


def checked(file=DONE, verify=False):
    data = c.load(file, config())
    if set(data) != {key(w, m) for w in WIDTHS for m in ARMS}:
        raise ValueError("Missing configuration")
    for w in WIDTHS:
        if len({data[key(w, m)]["adapter"] for m in ARMS}) != 4:
            raise ValueError("Repeated combination")
        for m in ARMS:
            record = data[key(w, m)]
            base, _, extra = spec(w, m)
            model, adapter = files(w, m)
            if (
                record["model"] != base["model"]
                or record["bytes"] != base["bytes"] + extra * 2
                or record["parameters"] != base["parameters"] + extra
                or record["bytes"] != model.stat().st_size + adapter.stat().st_size
                or (m == RESTORE and record != base)
            ):
                raise ValueError("Inconsistent cost")
            if verify and checksum(adapter) != record["adapter"]:
                raise ValueError("Changed adapter")
        if verify and checksum(model) != base["model"]:
            raise ValueError("Changed base")
    return data


def directions(gg):
    q = gg.GGUFReader(str(p.paths(p.BASE)[0]))
    g = b.plan.gains(q)[-1][b.indices()[0]].astype(float)
    return b.read_basis(NARROW, g)[0]


def load(gg, file):
    reader = gg.GGUFReader(str(file))
    if (
        float(reader.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8
        or len(reader.tensors) != 32
    ):
        raise ValueError("Unknown adapter")
    return {t.name: t.data.copy() for t in reader.tensors}


def project(data, U):
    import numpy as np

    mix, _ = b.indices()
    output = {}
    for name, x in data.items():
        if name.endswith(".ffn_down.weight.lora_a") and x.shape in (
            (4, 8448),
            (32, 8448),
        ):
            z = x.copy()
        elif name.endswith(".ffn_down.weight.lora_b") and x.shape in (
            (p.FULL, 4),
            (p.FULL, 32),
        ):
            z = p.keep(x, 0, b.RIGHT)
            start = b.LEFT * b.CUT
            z[start : start + b.CUT] = U.T @ x[mix].astype(float)
            if not pack.unchanged(x, z, 0):
                raise ValueError("Touched unrelated rows")
        else:
            raise ValueError("Unrecognized layer")
        if x.dtype.kind != "f" or x.dtype.itemsize != 2 or not np.isfinite(z).all():
            raise ValueError("Unsupported adapter type")
        output[name] = z
    return output


def identical(first, second):
    return first.keys() == second.keys() and all(
        v.shape == second[k].shape
        and v.dtype == second[k].dtype
        and v.tobytes() == second[k].tobytes()
        for k, v in first.items()
    )


def combine(old, joint, arm):
    if old.keys() != joint.keys() or arm not in ARMS:
        raise ValueError("Invalid combination")
    result = {}
    for k in old:
        last = k.startswith("blk.25.")
        take = arm == JOINT or (arm == LAST and last) or (arm == EARLY and not last)
        result[k] = joint[k] if take else old[k]
    return result


def validate(old, joint):
    if old.keys() != joint.keys() or len(old) != 32:
        raise ValueError("Different layers")
    for name, v in old.items():
        z = joint[name]
        last = name.startswith("blk.25.")
        if name.endswith(".ffn_down.weight.lora_a"):
            shapes = ((4, 8448), (32 if last else 4, 8448))
        elif name.endswith(".ffn_down.weight.lora_b"):
            shapes = ((p.FULL, 4), (p.FULL, 32 if last else 4))
        else:
            raise ValueError("Unexpected tensor")
        if (v.shape, z.shape) != shapes or (v.tobytes() == z.tobytes()) != (
            not last and name.endswith("lora_b")
        ):
            raise ValueError("Factor discrepancy")


def run():
    import bit_tensors

    if DONE.is_file():
        return checked(verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    gg = bit_tensors.library()
    record, (model, adapter) = source.layout(source.WIDE, source.JOINT)
    original, _, _ = spec(WIDE, RESTORE)
    if (
        record != source.frozen()["wide-joint"]
        or record["model"] != original["model"]
        or checksum(model) != original["model"]
    ):
        raise ValueError("Distinct base models")
    old, joint = load(gg, files(WIDE, RESTORE)[1]), load(gg, adapter)
    validate(old, joint)
    U = directions(gg)
    out = {}
    for w in WIDTHS:
        reference = old if w == WIDE else project(old, U)
        target = joint if w == WIDE else project(joint, U)
        if not identical(reference, load(gg, files(w, RESTORE)[1])):
            raise ValueError("Original projection did not repeat")
        for m in ARMS:
            label = key(w, m)
            model, dest = files(w, m)
            data = combine(reference, target, m)
            if w == NARROW and not identical(data, project(combine(old, joint, m), U)):
                raise ValueError("Exchange and projection disagree")
            if m != RESTORE:
                save_adapter(gg, dest, data, len(data))
            if not identical(data, load(gg, dest)):
                raise ValueError("Export drift")
            base, width, extra = spec(w, m)
            actual = sum(v.size for v in data.values())
            if actual != 16 * 4 * (8448 + width) + extra:
                raise ValueError("Parameter count")
            out[label] = {
                **base,
                "adapter": checksum(dest),
                "parameters": base["parameters"] + extra,
                "bytes": model.stat().st_size + dest.stat().st_size,
            }
            print(
                "Verified",
                label,
                out[label]["parameters"],
                out[label]["bytes"],
                flush=True,
            )
    c.save(DONE, cfg, out, lambda f: checked(f, True))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
