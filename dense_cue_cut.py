"""Assemble matched physical files entirely from existing packed blocks."""

import shutil
from pathlib import Path

import dense_cue_map as m
from binding_portable import checksum
from width_study import read

f, e, p, c, q = m.f, m.export, m.p, m.c, m.q
ROOT = m.ROOT / "files"
DONE = ROOT / "assembly.json"
CONTROL = ((p.CONDITIONAL, e.OWN), (p.LOCAL, e.MOVED))
WIDER = "wider"


def path(arm):
    if arm not in m.SORTS:
        raise ValueError("Unknown sort")
    return ROOT / (arm + ".gguf")


def config():
    return {
        "script": checksum(Path(__file__)),
        "map": read(m.DONE)["digest"],
        "program": checksum(Path(m.__file__)),
        "sources": {k: read(e.marker(k))["digest"] for k, _ in CONTROL},
        "bytes": p.SIZE,
        "parameters": p.PARAMS,
    }


def retained():
    return [
        [[i for i in range(m.B) if i not in z["scores"][k]["drop"]] for k, _ in CONTROL]
        for z in p.files()["layers"]
    ]


def plan(available, chosen):
    a, b = map(set, available)
    common = a & b
    switch = a ^ b
    if (
        len(common) + len(chosen) != 23
        or len(set(chosen)) != len(chosen)
        or not set(chosen) <= switch
        or 32 in a | b
        or any(len(set(x)) != 23 or x != sorted(x) for x in available)
    ):
        raise ValueError("Not a matched selection")
    return sorted(common | set(chosen))


def blocks(left, right, available, chosen):
    """Select by original index and verify the two sources agree on all shared bytes."""
    import numpy as np

    ids = plan(available, chosen)
    a, b = available
    if len(left) != len(a) or left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError("Changed tensor shape")
    result = []
    for j in ids:
        x = left[a.index(j)] if j in a else right[b.index(j)]
        if j in b and not np.array_equal(x, right[b.index(j)]):
            raise ValueError("Source scales differ")
        result.append(x)
    return np.stack(result)


def write_file(gg, books, layout, chosen, arm):
    import numpy as np

    dest = path(arm)
    tmp = dest.with_suffix(".partial")
    left, right = books
    if left.data_offset != right.data_offset or not np.array_equal(
        left.data[: left.data_offset], right.data[: right.data_offset]
    ):
        raise ValueError("Inconsistent headers")
    mapping = {
        f"blk.{i}.ffn_{role}.weight": i
        for i in range(m.N)
        for role in ("gate", "up", "down")
    }
    if len(layout) != len(chosen) or len(layout) != m.N:
        raise ValueError("Missing layers")
    shutil.copyfile(e.path(*CONTROL[0]), tmp)
    with tmp.open("r+b") as out:
        seen = set()
        for a, b in zip(left.tensors, right.tensors, strict=True):
            if (
                a.name != b.name
                or a.data_offset != b.data_offset
                or a.n_bytes != b.n_bytes
            ):
                raise ValueError("Changed input layout")
            if a.name not in mapping:
                if not np.array_equal(a.data, b.data):
                    raise ValueError("Unrelated tensor differs")
                continue
            if a.tensor_type.name != "Q3_K" or b.tensor_type != a.tensor_type:
                raise ValueError("Wrong type")
            i = mapping[a.name]
            data = blocks(p.packed(a, 23), p.packed(b, 23), layout[i], chosen[i])
            if ".ffn_down." in a.name:
                data = data.transpose(1, 0, 2)
            if data.nbytes != a.n_bytes:
                raise ValueError("Changed packing")
            out.seek(a.data_offset)
            out.write(np.ascontiguousarray(data))
            seen.add(a.name)
    if seen != set(mapping):
        raise ValueError("Missing projection")
    after = gg.GGUFReader(str(tmp))
    if (
        tmp.stat().st_size != p.SIZE
        or sum(int(z.n_elements) for z in after.tensors) != p.PARAMS
        or not np.array_equal(
            left.data[: left.data_offset], after.data[: after.data_offset]
        )
    ):
        raise ValueError("File dimensions changed")
    for a, b, z in zip(left.tensors, right.tensors, after.tensors, strict=True):
        if a.name != z.name or a.tensor_type != z.tensor_type:
            raise ValueError("Changed order")
        if a.name not in mapping:
            if not np.array_equal(a.data, z.data):
                raise ValueError("Changed unselected bytes")
            continue
        i = mapping[a.name]
        table = {
            j: data
            for source, ids in zip((a, b), layout[i], strict=True)
            for j, data in zip(ids, p.packed(source, 23), strict=True)
        }
        for j, data in zip(plan(layout[i], chosen[i]), p.packed(z, 23), strict=True):
            if not np.array_equal(table[j], data):
                raise ValueError("Wrong retained bytes")
    sha = checksum(tmp)
    if dest.exists() and checksum(dest) != sha:
        raise ValueError("Existing file changed")
    tmp.replace(dest)
    return sha


def records(file=DONE):
    data = c.load(file, config())
    if set(data["files"]) != set(m.SORTS) or len(set(data["files"].values())) != 3:
        raise ValueError("Missing or repeated sort")
    for arm, sha in data["files"].items():
        if path(arm).stat().st_size != p.SIZE or checksum(path(arm)) != sha:
            raise ValueError("Broken assembly")
    m.validate_scores(data["scores"], m.cases.TEST, (WIDER, *f.CUTS, *m.SORTS))
    return data


def main():
    import torch

    if DONE.exists():
        return records()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    plan0 = m.records()["plan"]["retain"]
    layout = retained()
    gg, engine = f.d.load_parent()
    before = q.m.base.fingerprint(engine.model)
    sources = {
        k: (e.path(k, a), e.records(k)["files"][a]["sha256"]) for k, a in CONTROL
    }
    for file, sha in sources.values():
        if checksum(file) != sha:
            raise ValueError("Input deployment changed")
    books = [gg.GGUFReader(str(file)) for file, _ in sources.values()]
    hashes = {}
    for arm in m.SORTS:
        hashes[arm] = write_file(gg, books, layout, plan0[arm], arm)
        print("Verified blocks", arm, flush=True)
    del books
    if len(set(hashes.values()) | {sha for _, sha in sources.values()}) != 5:
        raise ValueError("Identical assemblies")
    batches = list(m.encode(engine, m.panels()[m.cases.TEST]))

    def probe():
        return [m.summary(q.forward(engine, b), b[1][2]) for b in batches]

    with torch.no_grad():
        scores = {WIDER: probe()}
        for arm, (file, sha) in {
            **sources,
            **{name: (path(name), h) for name, h in hashes.items()},
        }.items():
            book = q.m.base.decode(gg, file, sha)
            with f.r.trade.b.f.apply(engine, book, [], sites=[]):
                scores[arm] = probe()
            print("Measured", arm, flush=True)
        if probe() != scores[WIDER]:
            raise ValueError("Failed full rollback")
    if cfg != config() or before != q.m.base.fingerprint(engine.model):
        raise ValueError("Model changed")
    c.save(DONE, cfg, {"files": hashes, "scores": scores}, records)


def job():
    from campaign import Work

    return Work(
        "cue-product-assemble",
        DONE,
        ("./torch-run", "dense_cue_cut.py"),
        (m.DONE, *(e.marker(k) for k, _ in CONTROL)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main()
