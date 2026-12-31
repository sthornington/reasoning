"""Give early, middle or late feed-forward layers the same physical group budget."""

from pathlib import Path

import dense_scale_curve as curve
import dense_scale_pack as d
from binding_portable import checksum
from width_study import read

f, j, c = d.f, d.j, d.c
ROOT = d.ROOT / "bands"
SCRIPT = Path(__file__)
READY = ROOT / "bands.json"
PAIRS = {"early": (0, 1), "middle": (10, 11), "late": (21, 22)}
ARMS = tuple(PAIRS)
SITES = tuple(
    k for k in f.LAYERS if k not in {v for pair in PAIRS.values() for v in pair}
)
COST = f.GROUPS - f.KEEP
CAP = 3


def config():
    return {
        "script": checksum(SCRIPT),
        "source": read(d.READY)["digest"],
        "rank": read(f.READY)["digest"],
        "profile": read(curve.READY)["digest"],
    }


def files(m):
    if m not in ARMS:
        raise ValueError("Unregistered allocation")
    return ROOT / (m + ".gguf"), ROOT / (m + ".lora.gguf")


def marginal(gram, dropped, k):
    return float(gram[k, k] + 2 * sum(gram[i, k] for i in (0, *dropped)))


def select(matrices, adapted):
    drop = {k: [] for k in SITES}
    for group in (True, False):
        allowed = [k for k in SITES if (k in adapted) == group]
        if len(allowed) * CAP < COST:
            raise ValueError("Insufficient common budget")
        for _ in range(COST):
            _cost, layer, index = min(
                (marginal(matrices[k], drop[k], idx), k, idx)
                for k in allowed
                if len(drop[k]) < CAP
                for idx in range(1, f.KEEP + 1)
                if idx not in drop[k]
            )
            drop[layer].append(index)
    return {str(k): sorted(i - 1 for i in values) for k, values in drop.items()}


def layout(m, removed, adapted):
    if m not in ARMS or set(removed) != set(map(str, SITES)):
        raise ValueError("Different candidates")
    for indices in removed.values():
        if (
            len(indices) > CAP
            or indices != sorted(set(indices))
            or not set(indices) <= set(range(f.KEEP))
        ):
            raise ValueError("Invalid extra cuts")
    keep = {}
    for k in f.LAYERS:
        if k in PAIRS[m]:
            keep[k] = list(range(f.GROUPS))
        else:
            keep[k] = [i for i in range(f.KEEP) if i not in removed.get(str(k), [])]
    for value in (False, True):
        if (
            sum(len(ids) - f.KEEP for k, ids in keep.items() if (k in adapted) == value)
            != 0
        ):
            raise ValueError("Unmatched base or adapter")
    return keep


def choose(gg, parent, ab):
    import numpy as np

    table = {v.name: v for v in parent.tensors}
    eps = float(parent.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    factors = {v.name: v.data for v in ab.tensors}
    adapted = {
        d.site(k)
        for k in factors
        if "ffn_down" in k and k.endswith(d.a.A) and d.site(k) in f.LAYERS
    }
    if len(adapted) != 14 or any(len(adapted & set(q)) != 1 for q in PAIRS.values()):
        raise ValueError("Different adapted layers")
    f.r.checked(c.BASE, verify=True)
    f.steps.capture().checked(c.BASE, verify=True)
    rows = f.checked()
    views = f.partitions(f.s.study()[f.s.TRAIN])
    matrices = {}
    for k in SITES:
        keep = rows[k]["keep"]
        total, raw = f.contributions(gg, table, factors, k, f.samples(k, False), eps)
        base = f.scale_data(table[f"blk.{k}.ffn_down.weight"])[:, keep]
        correction = f.effective(base, f.corrected(base, f.get_delta(k)))
        updated = total[keep] + raw[keep] * correction.T[:, None, :].astype("f")
        error = total.sum(axis=0) - updated.sum(axis=0)
        gram = f.gram(np.concatenate((error[None], updated), axis=0), views)
        if not np.isfinite(gram).all():
            raise ValueError("Invalid contribution energy")
        matrices[k] = gram
        del total, raw, updated
        print("Verified extra removal costs", k, flush=True)
    return select(matrices, adapted), adapted


def grouped(v, n):
    if "ffn_down" in v.name:
        return v.data.reshape(f.W, n, f.SIZE)
    return v.data.reshape(1, n, -1)


def base(gg, m, parent, small, keep):
    import numpy as np

    writer = j.d.previous.isolate(d)
    writer.WIDTHS = [
        len(keep[k]) * f.BLOCK if k in keep else d.HIDDEN for k in range(26)
    ]
    header, sizes = writer.directory(parent)
    path = files(m)[0]
    tmp = path.with_suffix(".partial")
    narrow = {v.name: v for v in small.tensors}
    with tmp.open("wb") as out:
        out.write(header)
        for v in parent.tensors:
            k = d.site(v.name)
            buf = v.data
            if k in keep and k not in PAIRS[m]:
                buf = np.ascontiguousarray(grouped(narrow[v.name], f.KEEP)[:, keep[k]])
            if (
                buf.nbytes != sizes[v.name]
                or out.write(memoryview(buf).cast("B")) != buf.nbytes
            ):
                raise ValueError("Invalid payload")
    test = gg.GGUFReader(str(tmp))
    if (
        test.fields[d.META].contents() != writer.WIDTHS
        or bytes(test.data[: test.data_offset]) != header
        or tmp.stat().st_size != len(header) + sum(sizes.values())
    ):
        raise ValueError("Incorrect directory or byte count")
    for old, new in zip(parent.tensors, test.tensors, strict=True):
        k = d.site(old.name)
        if old.name != new.name or old.tensor_type != new.tensor_type:
            raise ValueError("Unmatched projection")
        if k not in keep or k in PAIRS[m]:
            if tuple(old.shape) != tuple(new.shape) or not np.array_equal(
                old.data.view("u1"), new.data.view("u1")
            ):
                raise ValueError("Different complete layer")
            continue
        src = grouped(narrow[old.name], f.KEEP)
        dst = grouped(new, len(keep[k]))
        if new.shape[int("ffn_down" not in old.name)] != writer.WIDTHS[k]:
            raise ValueError("Wrong compact dimension")
        for i, h in enumerate(keep[k]):
            if not np.array_equal(src[:, h, :], dst[:, i, :]):
                raise ValueError("Changed stored block")
    tmp.replace(path)
    return sum(int(t.n_elements) for t in test.tensors)


def adapter(gg, m, ab, sub, keep):
    import numpy as np

    mats = {}
    narrow = {v.name: v.data for v in sub.tensors}
    for t in ab.tensors:
        k = d.site(t.name)
        data = t.data
        if k in keep and k not in PAIRS[m] and t.name.endswith(d.a.A):
            x = narrow[t.name]
            if "ffn_down" not in t.name or x.shape != (4, f.KEEP * f.BLOCK):
                raise ValueError("Incorrect adapter")
            data = np.concatenate(
                [x[:, i * f.BLOCK : (i + 1) * f.BLOCK] for i in keep[k]], axis=1
            )
        mats[t.name] = data
    d.a.write(gg, files(m)[1], mats)
    return sum(v.size for v in mats.values())


def checked(file=READY, verify=False):
    data = j.c.load(file, config())
    ref = d.checked()["refs"]["fit"]
    if len({r["model"] for r in data["refs"].values()}) != len(ARMS) or set(
        data["refs"]
    ) != set(ARMS):
        raise ValueError("Incomplete candidates")
    for m, rec in data["refs"].items():
        layout(m, data["removed"], set(data["adapted"]))
        if (
            rec["parameters"] != ref["parameters"]
            or rec["bytes"] != ref["bytes"]
            or rec["bytes"] != sum(p.stat().st_size for p in files(m))
        ):
            raise ValueError("Different cost")
        if verify:
            d.r.t.a.verify(rec, files(m))
    return data


def deployment(m):
    if m in (c.BASE, c.RESET):
        return d.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def run():
    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    curve.checked()
    gg = bit_tensors.library()
    sources = (d.original("padded"), d.deployment("fit"))
    loaded = []
    for _, ref, paths in sources:
        d.r.t.a.verify(ref, paths)
        loaded.extend(gg.GGUFReader(str(p)) for p in paths)
    parent, ab, small, sub = loaded
    if any(rd.fields["adapter.lora.alpha"].contents() != d.a.ALPHA for rd in (ab, sub)):
        raise ValueError("Wrong factor scale")
    removed, adapted = choose(gg, parent, ab)
    refs = {}
    for m in ARMS:
        keep = layout(m, removed, adapted)
        count = base(gg, m, parent, small, keep) + adapter(gg, m, ab, sub, keep)
        paths = files(m)
        refs[m] = {
            "model": checksum(paths[0]),
            "adapter": checksum(paths[1]),
            "parameters": count,
            "bytes": sum(p.stat().st_size for p in paths),
        }
        print("Verified allocation", m, count, refs[m]["bytes"], flush=True)
    for _, ref, paths in sources:
        d.r.t.a.verify(ref, paths)
    j.c.save(
        READY,
        cfg,
        {"refs": refs, "adapted": sorted(adapted), "removed": removed},
        lambda file: checked(file, True),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
