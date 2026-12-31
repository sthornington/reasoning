"""Pack the two stages into one model and test matched eight-wide alternatives."""

import sys
from pathlib import Path
from statistics import fmean

import dense_card_layers as d
from binding_portable import checksum
from width_study import read

m = d.m
t = d.r.t
p, c, s = m.pack, m.c, m.s
ROOT = d.ROOT / "union"
DONE = ROOT / "files.json"
UNION, HEAL, DAMAGE, LOW = ARMS = ("union", "restore", "damage", "low")
C, X, D = "contrast", "two", "dual"


def choices(base, other, values):
    m.mask(base)
    m.mask(other)
    relevant = sorted(set(p.ADAPTED) - set(base))
    combined = sorted(set(base) | set(other))
    if (
        len(relevant) != 12
        or len(combined) != 8
        or not set(combined) - set(base) <= set(relevant)
    ):
        raise ValueError("Incompatible cross")
    plans = {UNION: combined}
    for name, metric, direction in (
        (HEAL, d.REPAIR, -1),
        (DAMAGE, d.HARM, -1),
        (LOW, d.REPAIR, 1),
    ):

        def key(j, direction=direction, metric=metric):
            return direction * fmean(v[0] for v in values[metric][j]), j

        plans[name] = sorted([*base, *sorted(relevant, key=key)[:2]])
    return plans


def plans():
    by_layer = d.checked()[2]
    other = m.frozen()[0][m.TWO]
    return choices(d.base_layers(), other, by_layer)


def shape(layers):
    if (
        len(layers) != 8
        or layers != sorted(set(layers))
        or not set(layers) <= set(range(26))
        or len(set(layers) & set(p.ADAPTED)) != 6
    ):
        raise ValueError("Unexpected layer budget")
    widths = [p.FULL if j in layers else p.CUT for j in range(26)]
    removed = (p.FULL - p.CUT) * 18
    adapter = (p.FULL - p.CUT) * 10 * 4
    return {
        "layers": layers,
        "widths": widths,
        "parameters": p.BASE_PARAMS - removed * 3 * 3072 - adapter,
        "payload": p.BASE_BYTES - removed // p.BLOCK * 110 * 3 * 3072 - 2 * adapter,
    }


def paths(arm):
    if arm in (C, X):
        return d.r.pack.paths(arm)
    if arm == D:
        return t.paths(t.RESET)
    if arm not in ARMS:
        raise ValueError("Unknown deployment")
    return ROOT / (arm + ".gguf"), ROOT / (arm + ".adapter.gguf")


def config():
    return {
        "driver": checksum(Path(__file__)),
        "writer": checksum(Path(p.__file__)),
        "evidence": read(d.FIT)["digest"],
        "cross": read(d.r.pack.DONE)["digest"],
        "parent": s.files(s.WIDE)[1],
    }


def checked(file=DONE):
    selected = plans()
    data = c.load(file, config())
    if set(data) != set(ARMS):
        raise ValueError("Missing export")
    for name, rec in data.items():
        expected = shape(selected[name])
        if (
            any(rec[k] != v for k, v in expected.items())
            or rec["bytes"] != sum(x.stat().st_size for x in paths(name))
            or not 0 <= rec["bytes"] - rec["payload"] <= 160
        ):
            raise ValueError("Wrong deployment")
    if len({r["bytes"] for r in data.values()}) != 1 or len(
        {r["model"] for r in data.values()}
    ) != len(set(map(tuple, selected.values()))):
        raise ValueError("Different budgets or duplicate cuts")
    return data


def verify(arm):
    if arm == D:
        return t.spec(t.RESET)
    if arm in (C, X):
        return d.r.pack.verify(arm)
    rec = checked()[arm]
    if [checksum(x) for x in paths(arm)] != [rec["model"], rec["adapter"]]:
        raise ValueError("Modified deployment")
    return rec


def build():
    import bit_tensors

    if DONE.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    gg = bit_tensors.library()
    cfg = config()
    parents = [gg.GGUFReader(str(path)) for path in s.verify(s.WIDE)]
    ids = p.keep_ids()
    records = {}
    for arm, keep in plans().items():
        rec = shape(keep)
        files = paths(arm)
        model, adapter = [
            p.write_one(gg, parent, rec["widths"], ids, path, bool(j))
            for j, (parent, path) in enumerate(zip(parents, files, strict=True))
        ]
        size = sum(path.stat().st_size for path in files)
        if (
            model[1] + adapter[1] != rec["parameters"]
            or size != rec["payload"] + model[2]
            or adapter[2]
        ):
            raise ValueError("Parameter mismatch")
        records[arm] = {**rec, "bytes": size, "model": model[0], "adapter": adapter[0]}
        print("Verified", arm, keep, size, rec["parameters"], flush=True)
    s.verify(s.WIDE)
    c.save(DONE, cfg, records, checked)


def job():
    from campaign import Work

    return Work(
        "card-union-pack",
        DONE,
        ("./run-block-cut", "--card-union"),
        (d.FIT, d.r.pack.DONE),
    )


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise ValueError("Unexpected arguments")
    from route_revision import report_identifiers

    with report_identifiers():
        build()
