"""Rebuild one input factor at a time, then run entirely without coordinate swaps."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_finish_probe as p
from binding_portable import checksum
from width_study import read

u, t, f, a, c = p.u, p.t, p.f, p.a, p.c
ROOT = u.ROOT / "factors"
INDEX = ROOT / "spans.json"
HIGH, WEAK, LOW, BACK = ARMS = ("high", "weak", "low", "reverse")


def files(k):
    return a.adapter(k), f.path(k, p.EDIT)


def spec():
    return {
        "driver": checksum(Path(__file__)),
        "fits": [read(f.marker(k))["digest"] for k in a.LAYOUTS],
    }


def spans(file=INDEX):
    data = c.load(file, spec())
    if set(data) != set(a.LAYOUTS):
        raise ValueError("Missing file")
    for k, items in data.items():
        end = 0
        if set(items) != set(map(str, p.SITES)):
            raise ValueError("Missing factor")
        for name, (start, size) in sorted(items.items(), key=lambda z: z[1][0]):
            if start < end or size != 2 * f.rank(k, int(name)) * a.sizes(k):
                raise ValueError("Invalid span")
            end = start + size
        if end > files(k)[0].stat().st_size:
            raise ValueError("Truncated file")
    return data


def transfer(base, other, span):
    i, n = span
    if not (len(base) == len(other) and i >= 0 and n > 0 and i + n <= len(base)):
        raise ValueError("Invalid exchange")
    z = base[:i] + other[i : i + n] + base[i + n :]
    if z == base:
        raise ValueError("No change in this layer")
    return z


def inventory():
    import bit_tensors

    gg = bit_tensors.library()
    data = {}
    for k in a.LAYOUTS:
        left, right = files(k)
        doc = f.checked(k, deep=True)
        if (
            checksum(left) != f.config(k)["starting"]
            or checksum(right) != doc["models"][p.EDIT]
        ):
            raise ValueError("Invalid endpoints")

        def ranges(src):
            rd = gg.GGUFReader(str(src))
            return {z.name: [int(z.data_offset), int(z.n_bytes)] for z in rd.tensors}

        table = ranges(left)
        if table != ranges(right) or len(table) != 32:
            raise ValueError("Changed layout")
        data[k] = {str(j): table[a.p.f.names(j)[0]] for j in p.SITES}
        old, new = left.read_bytes(), right.read_bytes()
        recovered = new
        for span in data[k].values():
            recovered = transfer(recovered, old, span)
        if recovered != old:
            raise ValueError("Changed bytes outside inputs")
    ROOT.mkdir(exist_ok=True, parents=True)
    if INDEX.exists():
        if spans() != data:
            raise ValueError("Changed tensors")
    else:
        c.save(INDEX, spec(), data, spans)
    print("Checked all input spans and fixed output factors", flush=True)


def marker(k):
    a.sizes(k)
    return ROOT / (k + ".json")


def adapter(k, arm):
    if arm == t.st.RESET:
        return a.adapter(k)
    if arm not in ARMS:
        raise ValueError("Unregistered edit")
    return marker(k).with_name(k + "-" + arm + ".gguf")


def config(k):
    return {
        "layout": k,
        "index": read(INDEX)["digest"],
        "selection": read(p.path(a.WIDE, u.FIND))["digest"],
        "replication": read(p.path(k, u.REPEAT))["digest"],
        "sites": list(p.frozen()),
        "runner": checksum(Path(__file__)),
    }


def replacements(old, new, table, sites):
    if len(set(sites)) != 3 or len(sites) != 3:
        raise ValueError("Overlapping interventions")
    models = {}
    for arm, layer in zip(ARMS, (*sites, sites[0]), strict=True):
        base, donor = (old, new) if arm == BACK else (new, old)
        span = table[str(layer)]
        models[arm] = transfer(base, donor, span)
        if transfer(models[arm], base, span) != base:
            raise ValueError("Did not recover endpoint")
    return models


def checked(k, file=None):
    cfg = config(k)
    doc = c.load(file or marker(k), cfg)
    old, new = files(k)
    if (
        checksum(old) != f.config(k)["starting"]
        or checksum(new) != f.checked(k)["models"][p.EDIT]
        or set(doc) != set(ARMS)
    ):
        raise ValueError("Unrecognized endpoints")
    expected = replacements(
        old.read_bytes(), new.read_bytes(), spans()[k], cfg["sites"]
    )
    for arm, raw in expected.items():
        dest = adapter(k, arm)
        if dest.read_bytes() != raw or checksum(dest) != doc[arm]["sha256"]:
            raise ValueError("Wrong weight edit")
        p.validate(doc[arm]["scores"])
    return doc


def run(k):
    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    ref = p.config(k, u.REPEAT)
    p.material(k, ref)
    baselines = p.checked(k, u.REPEAT)
    ids = u.checked()[u.REPEAT]
    old, new = files(k)
    models = replacements(old.read_bytes(), new.read_bytes(), spans()[k], cfg["sites"])
    doc = {}
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)

        def replay(key, src):
            observed = p.scores(p.capture(k, ids, src, folder, key))
            if observed != baselines[key]:
                raise ValueError("Changed decisions after reload")

        replay(p.EDIT, new)
        for arm, raw in models.items():
            dst = adapter(k, arm)
            pending = folder / (arm + ".gguf")
            pending.write_bytes(raw)
            if (
                dst.exists() and dst.read_bytes() != raw
            ) or pending.read_bytes() != raw:
                raise ValueError("Conflicting weights")
            pending.replace(dst)
            observed = p.scores(p.capture(k, ids, dst, folder, arm))
            doc[arm] = {"sha256": checksum(dst), "scores": observed}
        replay(p.FULL, old)
        replay(p.EDIT, new)
    p.material(k, ref)
    c.save(marker(k), cfg, doc, lambda file: checked(k, file))
    print(
        "Tested single-factor files without donors and verified both endpoints",
        k,
        flush=True,
    )


def jobs():
    from campaign import Work

    yield Work(
        "finish-inventory",
        INDEX,
        ("./torch-run", "dense_finish_edit.py", "inventory"),
        tuple(f.marker(k) for k in a.LAYOUTS),
    )
    for k in a.LAYOUTS:
        yield Work(
            "finish-edit-" + k,
            marker(k),
            (*c.d.job().command[:-2], "dense_finish_edit.py", k),
            (INDEX, p.path(k, u.REPEAT)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["inventory"]:
            inventory()
        else:
            run(*sys.argv[1:])
