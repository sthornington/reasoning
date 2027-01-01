"""Cross two physical first-layer selections and leave all later bytes intact."""

import hashlib
from pathlib import Path

import dense_scale_carry_evaluate as prior
from binding_portable import checksum
from width_study import read

old, s = prior.pack, prior.s
j, c, f = old.j, old.c, old.f
ROOT = old.ROOT / "splice"
READY = ROOT / "files.json"
SCRIPT = Path(__file__)
# First item supplies layer 0, second supplies the rest.
SOURCES = {
    tag + str(n): (left + str(n), right + str(n))
    for n in s.CUTS
    for tag, left, right in (
        ("restore", "joint", "carry"),
        ("inject", "carry", "joint"),
    )
}
ARMS = tuple(SOURCES)
REFS = tuple(dict.fromkeys(item for pair in SOURCES.values() for item in pair))
BASE = ("down", "gate", "up")
NAMES = (
    {f"blk.0.ffn_{part}.weight" for part in BASE},
    {"blk.0.ffn_down.weight.lora_a", "blk.0.ffn_down.weight.lora_b"},
)


def config():
    return {
        "driver": checksum(SCRIPT),
        "parents": [
            read(x)["digest"] for x in (prior.READY, old.READY, old.previous.READY)
        ],
        "sources": {k: list(v) for k, v in SOURCES.items()},
    }


def files(m):
    if m not in ARMS:
        raise ValueError("Unexpected hybrid")
    return ROOT / (m + ".gguf"), ROOT / (m + ".lora.gguf")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    parents = old.previous.checked()["refs"] | old.checked()["refs"]
    refs = doc["refs"]
    if set(refs) != set(ARMS) or len({v["model"] for v in refs.values()}) != len(ARMS):
        raise ValueError("Repeated or missing hybrid")
    for m, ref in refs.items():
        for name in SOURCES[m]:
            parent = parents[name]
            if parent["model"] == ref["model"] or any(
                parent[k] != ref[k] for k in ("parameters", "bytes")
            ):
                raise ValueError("File or cost mismatch")
        if sum(p.stat().st_size for p in files(m)) != ref["bytes"]:
            raise ValueError("Hybrid size changed")
        if verify:
            f.r.t.a.verify(ref, files(m))
    return doc


def deployment(m):
    if m in (c.BASE, c.RESET, *REFS):
        return old.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def ranges(a, b, names):
    if (
        a.data_offset != b.data_offset
        or a.data[: a.data_offset].tobytes() != b.data[: b.data_offset].tobytes()
    ):
        raise ValueError("Incompatible GGUF headers")
    selected = []
    for x, y in zip(a.tensors, b.tensors, strict=True):
        if (x.name, x.data_offset, x.n_bytes) != (y.name, y.data_offset, y.n_bytes):
            raise ValueError("Tensor layouts differ")
        if x.name in names:
            selected.append((x.data_offset, x.n_bytes))
    if len(selected) != len(names):
        raise ValueError("Missing exchange tensor")
    return sorted(selected)


def segments(size, sites):
    offset = 0
    if not sites:
        raise ValueError("Empty exchange")
    for start, length in sites:
        if not (offset <= start < start + length <= size):
            raise ValueError("Invalid exchange range")
        if offset < start:
            yield False, offset, start - offset
        yield True, start, length
        offset = start + length
    if offset < size:
        yield False, offset, size - offset


def exchange(donor, recipient, dest, sites, before):
    size = recipient.stat().st_size
    if size != donor.stat().st_size or dest in (recipient, donor):
        raise ValueError("Mismatched exchange")
    temporary = dest.with_suffix(".partial")
    with donor.open("rb") as a, recipient.open("rb") as b, temporary.open("wb") as h:
        for use, start, length in segments(size, sites):
            src = a if use else b
            src.seek(start)
            while length:
                buf = src.read(min(length, 8 << 20))
                if not buf:
                    raise ValueError("Truncated source")
                h.write(buf)
                length -= len(buf)
    reverse = hashlib.sha256()
    with donor.open("rb") as a, recipient.open("rb") as b, temporary.open("rb") as h:
        for use, start, length in segments(size, sites):
            a.seek(start)
            b.seek(start)
            while length:
                n = min(length, 8 << 20)
                hybrid = h.read(n)
                if len(hybrid) != n or hybrid != (a if use else b).read(n):
                    raise ValueError("Unintended byte changed")
                reverse.update(b.read(n) if use else hybrid)
                length -= n
        if h.read(1) or reverse.hexdigest() != before:
            raise ValueError("Undo did not recover source")
    temporary.replace(dest)
    return checksum(dest)


def run():
    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    prior.checked()
    gg = bit_tensors.library()
    refs = {}
    for n in s.CUTS:
        left, right = "joint" + str(n), "carry" + str(n)
        parents = {m: old.deployment(m)[1:] for m in (left, right)}
        for ref, paths in parents.values():
            f.r.t.a.verify(ref, paths)
        arms = ("restore" + str(n), "inject" + str(n))
        for m in arms:
            refs[m] = {k: parents[left][0][k] for k in ("parameters", "bytes")}
        for i, field in enumerate(("model", "adapter")):
            books = [gg.GGUFReader(str(paths[i])) for _, paths in parents.values()]
            sites = ranges(*books, NAMES[i])
            for m in arms:
                a, b = SOURCES[m]
                refs[m][field] = exchange(
                    parents[a][1][i],
                    parents[b][1][i],
                    files(m)[i],
                    sites,
                    parents[b][0][field],
                )
        for ref, paths in parents.values():
            f.r.t.a.verify(ref, paths)
        print("Verified reciprocal cuts", n, refs[arms[0]]["bytes"], flush=True)
    j.c.save(READY, cfg, {"refs": refs}, lambda file: checked(file, True))


def job():
    from campaign import Work

    return Work(
        "splice-pack",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--splice-pack"),
        (prior.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
