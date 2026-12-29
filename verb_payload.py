"""Export only the alternative Q6 rows. Verify with just the original and the patch."""

import hashlib


def offsets(cfg):
    return [cfg["offset"] + cfg["stride"] * i for i in cfg["rows"]]


def packet(source, patch, cfg):
    """Check both full-file hashes in one streaming pass. The edited file is unnecessary."""
    width = cfg["stride"]
    locations = offsets(cfg)
    if width <= 0 or len(locations) != 2 or len(patch) != width * len(locations):
        raise ValueError("Invalid row payload")
    original, edited = hashlib.sha256(), hashlib.sha256()
    before = [None] * len(locations)
    with source.open("rb") as fp:

        def copy_until(stop):
            if fp.tell() > stop:
                raise ValueError("Overlapping or misplaced rows")
            while fp.tell() < stop:
                chunk = fp.read(min(1 << 22, stop - fp.tell()))
                if not chunk:
                    raise ValueError("Short original")
                original.update(chunk)
                edited.update(chunk)

        for pos, i in sorted((pos, i) for i, pos in enumerate(locations)):
            copy_until(pos)
            row = fp.read(width)
            new = patch[i * width : (i + 1) * width]
            if len(row) != width or row == new:
                raise ValueError("Truncated or unchanged row")
            original.update(row)
            edited.update(new)
            before[i] = row
        copy_until(cfg["bytes"])
        if fp.read(1) or [original.hexdigest(), edited.hexdigest()] != cfg["models"]:
            raise ValueError("Source and patch do not reproduce the verified files")
    return b"".join(before) + patch


def path(root, cfg):
    return root / "rows" / (cfg["models"][1] + ".bin")


def export(root, source, edited, cfg):
    target = path(root, cfg)
    if target in (source, edited) or source == edited:
        raise ValueError("Overlapping source and destination")
    with edited.open("rb") as fp:
        pieces = []
        for pos in offsets(cfg):
            fp.seek(pos)
            pieces.append(fp.read(cfg["stride"]))
    patch = b"".join(pieces)
    result = packet(source, patch, cfg)
    if target.exists():
        if target.read_bytes() != patch:
            raise ValueError("Existing patch differs from export")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".partial")
        tmp.write_bytes(patch)
        if tmp.read_bytes() != patch:
            raise ValueError("Patch readback failed")
        tmp.replace(target)
    return result


def pack(n, method):
    import verb_switch as s

    cfg = s.config(n, method)
    base, update = [s.c.m.path(k) for k in s.keys(n, method)]
    raw = export(s.ROOT, base, update, cfg)
    if len(raw) != 10080:
        raise ValueError("Wrong switch payload")
    print(
        n,
        method,
        "alternate bytes",
        path(s.ROOT, cfg).stat().st_size,
        "total data bytes",
        cfg["bytes"] + len(raw) // 2,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int, choices=(24, 19))
    parser.add_argument("target", choices=("matched", "pooled", "reversed"))
    args = parser.parse_args()
    pack(args.width, args.target)
