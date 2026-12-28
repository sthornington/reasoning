"""Change one down projection in a physical file and check its complete deployment."""

import argparse

import month_trace as m
import packed_gain as pg
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

z, t = m.z, m.z.t
EDITS = {"monthlow": (8, 0.75), "monthsite": (23, 0.75), "monthhigh": (8, 1.25)}
GUIDES = {"14B-matched": "", "8B-matched": "e"}


def keys(n, teacher):
    return [f"track-{n}-{GUIDES[teacher]}{name}" for name in EDITS]


def guide(kind):
    if kind not in t.MONTH:
        raise ValueError("Not a month control")
    return "8B-matched" if kind.startswith("e") else "14B-matched"


def source(n, teacher):
    return z.keys(n, teacher)[0]


def marker(n, teacher):
    return z.marker(n, teacher).with_name(f"month-pack-{n}-{teacher}.json")


def config(n, teacher):
    base = source(n, teacher)
    trace = m.checked(base)
    if trace["original"]["selected"] != ["mlp-23", "mlp-8"]:
        raise ValueError("Unexpected localization")
    return {
        **t.spec(n),
        "input": z.checked(base)["sha256"],
        "base": base,
        "month": 1,
        "trace": read(m.marker(base))["digest"],
        "plan": {
            k: list(pair)
            for k, pair in zip(keys(n, teacher), EDITS.values(), strict=True)
        },
    }


def verify(doc, cfg):
    data = doc["data"]
    if (
        doc["spec"] != cfg
        or doc["digest"] != digest(data)
        or set(data) != set(cfg["plan"])
    ):
        raise ValueError("Changed projection edit")
    if len({cfg["input"], *(x["sha256"] for x in data.values())}) != 4:
        raise ValueError("Duplicate deployment")
    for k, x in data.items():
        if (
            t.path(k).stat().st_size != cfg["bytes"]
            or len(x["sha256"]) != 64
            or not 0 < x["updated"] <= z.b.f.HIDDEN * cfg["width"] // z.b.BLOCK
        ):
            raise ValueError("Unexpected scale count or file size")
    return data


def checked(k):
    n, kind = t.role(k)
    teacher = guide(kind)
    cfg = config(n, teacher)
    return {**cfg, **verify(read(marker(n, teacher)), cfg)[k]}


def run(n, teacher):
    import torch

    import bit_tensors

    torch.set_num_threads(2)
    gg = bit_tensors.library()
    cfg = config(n, teacher)
    parent = t.path(cfg["base"])
    if checksum(parent) != cfg["input"]:
        raise ValueError("Changed source file")
    data = {}
    for key, (layer, gain) in cfg["plan"].items():
        factors = [None] * z.b.f.N
        factors[layer] = torch.full((z.b.f.HIDDEN, n), gain)
        sha, counts = pg.export(gg, parent, key, factors, cfg, only=layer)
        file = gg.GGUFReader(str(t.path(key)))
        name = z.b.f.o.names(layer)[-1]
        tensor = next(v for v in file.tensors if v.name == name)
        matrix = bit_tensors.decode(tensor, "cpu")
        if (
            matrix.shape != (z.b.f.HIDDEN, cfg["width"])
            or checksum(t.path(key)) != sha
            or len(counts) != 1
        ):
            raise ValueError("Projection reload failed")
        data[key] = {"updated": counts[0], "sha256": sha}
        print(key, counts[0], cfg["bytes"], flush=True)
    if checksum(parent) != cfg["input"]:
        raise ValueError("Changed source file")
    doc = {"spec": cfg, "data": data, "digest": digest(data)}
    verify(doc, config(n, teacher))
    write(marker(n, teacher), doc)
    checked(keys(n, teacher)[0])


def job(n, teacher):
    from campaign import Work

    return Work(
        f"month-pack-{n}-{teacher}",
        marker(n, teacher),
        ("./torch-run", "month_pack.py", str(n), teacher),
        (m.marker(source(n, teacher)),),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("n", type=int, choices=t.WIDTHS)
    cli.add_argument("teacher", choices=GUIDES)
    args = cli.parse_args()
    run(args.n, args.teacher)
