"""Build exact, reversible single-layer exchanges between the two nested cut controls."""

from pathlib import Path

import dense_scale_memory_pack as parent
from binding_portable import checksum
from width_study import read

f, c, j = parent.f, parent.c, parent.j
SCRIPT = Path(__file__)
ROOT = parent.ROOT / "exchanges"
READY = ROOT / "files.json"
LEFT, RIGHT = "residual14", "scrambled14"
SITES = (1, 4, 5, 8, 13, 15)
ADAPTED = (5, 8, 13, 15)
CHOICES = {
    f"{way}{k}": (k, a, b)
    for k in SITES
    for way, a, b in (("add", LEFT, RIGHT), ("omit", RIGHT, LEFT))
}
ARMS = tuple(CHOICES)


def config():
    return {
        "script": checksum(SCRIPT),
        "reader": checksum(parent.SCRIPT),
        "masks": read(parent.study.READY)["digest"],
        "parents": read(parent.READY)["digest"],
    }


def changes(rows):
    sites = {}
    for k, row in enumerate(rows):
        a, b = (row["keep"][m] for m in (LEFT, RIGHT))
        if any(
            len(x) != 19 or sorted(set(x)) != x or not set(x) <= set(range(33))
            for x in (a, b)
        ):
            raise ValueError("Unexpected width or order")
        if a != b:
            one, two = set(a) - set(b), set(b) - set(a)
            if len(one) != 1 or len(two) != 1:
                raise ValueError("Need exactly one exchange")
            sites[k] = (one.pop(), two.pop())
    if tuple(sites) != SITES or len(rows) != 23:
        raise ValueError("Different six sites")
    return sites


def files(m):
    if m in (LEFT, RIGHT):
        return parent.files(m)
    if m not in ARMS:
        raise ValueError("Unknown swap")
    return ROOT / (m + ".gguf"), ROOT / (m + ".lora.gguf")


def deployment(m):
    if m in (LEFT, RIGHT, c.BASE, c.RESET):
        return parent.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def grouped(tensor, adapter):
    if adapter:
        return tensor.data.reshape(4, 19, 256)
    if ".ffn_down." in tensor.name:
        return tensor.data.reshape(f.W, 19, f.SIZE)
    return tensor.data.reshape(1, 19, -1)


def ranges(pair, masks, adapter):
    """Require all shared group bytes to agree in source coordinates."""
    import numpy as np

    p, q = pair
    result = {k: [] for k in SITES}
    if p.data_offset != q.data_offset or len(p.data) != len(q.data):
        raise ValueError("Changed size")
    for a, b in zip(p.tensors, q.tensors, strict=True):
        if (
            a.name != b.name
            or a.tensor_type != b.tensor_type
            or a.n_bytes != b.n_bytes
            or a.data_offset != b.data_offset
            or tuple(a.shape) != tuple(b.shape)
        ):
            raise ValueError("Changed layout")
        k = parent.d.site(a.name)
        if k not in SITES or (adapter and not a.name.endswith(f.a.A)):
            continue
        if adapter and ".ffn_down." not in a.name:
            raise ValueError("Unknown adapter factor")
        left, right = (masks[k]["keep"][m] for m in (LEFT, RIGHT))
        x, y = grouped(a, adapter), grouped(b, adapter)
        for group in set(left) & set(right):
            if not np.array_equal(x[:, left.index(group)], y[:, right.index(group)]):
                raise ValueError("Shared channel changed")
        if np.array_equal(x, y):
            raise ValueError("Missing physical exchange")
        result[k].append((int(a.data_offset), int(a.data_offset + a.n_bytes)))
    if any(len(v) != (int(k in ADAPTED) if adapter else 3) for k, v in result.items()):
        raise ValueError("Missing feed-forward tensor")
    verify_bytes(
        p.data, q.data, sorted(part for ranges in result.values() for part in ranges)
    )
    return result


def verify_bytes(have, base, spans, donor=None):
    """Compare every byte, including headers, padding and the inverse edit."""
    import numpy as np

    def equal(a, b, left, right):
        for start in range(left, right, 4 << 20):
            end = min(start + (4 << 20), right)
            if not np.array_equal(a[start:end], b[start:end]):
                raise ValueError("Unexpected bytes in deployment")

    if len(have) != len(base) or (donor is not None and len(donor) != len(have)):
        raise ValueError("Unequal file lengths")
    cursor = 0
    for start, end in spans:
        if not cursor <= start < end <= len(base):
            raise ValueError("Overlapping exchange")
        equal(have, base, cursor, start)
        if donor is not None:
            equal(have, donor, start, end)
        cursor = end
    equal(have, base, cursor, len(base))


def write_one(target, base, donor, spans):
    import numpy as np

    def audit(path):
        content = np.memmap(path, mode="c", dtype="u1")
        verify_bytes(content, base, spans, donor)
        for start, end in spans:
            content[start:end] = base[start:end]
        verify_bytes(content, base, [])

    if target.exists():
        audit(target)
        return checksum(target)
    tmp = target.with_suffix(".partial")
    cursor = 0
    with tmp.open("wb") as out:
        for start, end in spans:
            out.write(memoryview(base[cursor:start]))
            out.write(memoryview(donor[start:end]))
            cursor = end
        out.write(memoryview(base[cursor:]))
    audit(tmp)
    sha = checksum(tmp)
    tmp.replace(target)
    return sha


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    refs = doc["refs"]
    parents = parent.checked()["refs"]
    if (
        set(refs) != set(ARMS)
        or len(
            {r["model"] for r in refs.values()}
            | {parents[m]["model"] for m in (LEFT, RIGHT)}
        )
        != 14
    ):
        raise ValueError("Duplicate or missing swap")
    for m, ref in refs.items():
        k, a, _ = CHOICES[m]
        if (
            any(ref[key] != parents[a][key] for key in ("parameters", "bytes"))
            or sum(p.stat().st_size for p in files(m)) != ref["bytes"]
            or (ref["adapter"] == parents[a]["adapter"]) != (k not in ADAPTED)
        ):
            raise ValueError("Unexpected cost or adapter")
        if verify:
            f.r.t.a.verify(ref, files(m))
    return doc


def run():
    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    parents = parent.checked()["refs"]
    masks = parent.study.checked()
    changes(masks)
    gg = bit_tensors.library()
    refs = {m: dict(parents[a]) for m, (_, a, b) in CHOICES.items()}
    for i, key in enumerate(("adapter", "model")):
        idx = 1 - i
        paths = {m: files(m)[idx] for m in (LEFT, RIGHT)}
        for m, p in paths.items():
            if checksum(p) != parents[m][key]:
                raise ValueError("Changed source")
        readers = {m: gg.GGUFReader(str(p)) for m, p in paths.items()}
        locations = ranges((readers[LEFT], readers[RIGHT]), masks, idx == 1)
        for m, (k, a, b) in CHOICES.items():
            spans = sorted(locations[k])
            refs[m][key] = write_one(
                files(m)[idx], readers[a].data, readers[b].data, spans
            )
            print("Verified reversible exchange", key, m, len(spans), flush=True)
        for m, p in paths.items():
            if checksum(p) != parents[m][key]:
                raise ValueError("Changed parent during export")
    j.c.save(READY, cfg, {"refs": refs}, lambda tmp: checked(tmp, True))


def export_job():
    from campaign import Work

    return Work(
        "exchange-six-export",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--exchange-six"),
        (parent.READY, parent.study.TEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
