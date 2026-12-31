"""Test matching and month-switched queries and outputs in the reloaded student."""

import sys
from pathlib import Path

import dense_source_pick as pick
from binding_portable import checksum
from width_study import read

tap, data, c = pick.tap, pick.data, pick.c
RULES = ("unchanged", "query", "wrong query", "output", "wrong output")


def folder(index):
    if index not in range(pick.COUNT):
        raise ValueError("Unregistered head")
    return data.ROOT / f"head-{index}"


def marker(index):
    return folder(index) / "result.json"


def cfg(index):
    return {
        "code": checksum(Path(__file__)),
        "rank": index,
        "selection": read(pick.DONE)["digest"],
        "site": pick.checked()[index][:2],
        "source": pick.cfg(),
    }


def checked(index, path=None):
    record = c.load(path or marker(index), cfg(index))
    rows = tap.verify(record["scores"], data.N * len(RULES))
    if rows[:: len(RULES)] != tap.checked(tap.PEAK)["rows"]:
        raise ValueError("Changed original logits")
    if any(rows[i :: len(RULES)] == rows[:: len(RULES)] for i in range(1, len(RULES))):
        raise ValueError("Inactive intervention")
    return rows


def write(src, dst, layer, head, n):
    if not (0 <= layer < tap.L and 0 <= head < 32 and n > 0 and n % 4 == 0):
        raise ValueError("Invalid head or incomplete set")
    size = tap.D * 4
    with src.open("rb") as f, dst.open("wb") as g:
        for i in range(n):
            for offset in (0, tap.Q + 3 * tap.K):
                for slot in (i, i ^ 2):
                    start = (slot * tap.L + layer) * tap.WIDTH + offset + head * tap.D
                    f.seek(start * 4)
                    piece = f.read(size)
                    if len(piece) != size:
                        raise ValueError("Missing donor")
                    g.write(piece)
    if dst.stat().st_size != 4 * n * size:
        raise ValueError("Incomplete donor data")


def run(index):
    if marker(index).is_file():
        return checked(index)
    cfg0 = cfg(index)
    layer, head = cfg0["site"]
    for k in tap.FILES:
        tap.checked(k)
    _, files = tap.setup(tap.PEAK)
    dest = folder(index)
    dest.mkdir(exist_ok=True, parents=True)
    patches = dest / "states.bin"
    write(tap.trace(tap.WIDE), patches, layer, head, data.N)
    rows = tap.forward(
        tap.PEAK, files, dest / "empty.bin", dest / "patch.log", (patches, layer, head)
    )
    c.save(marker(index), cfg0, {"scores": rows}, lambda p: checked(index, p))
    print(
        "Verified query, output, donor reversal and rollback",
        index,
        layer,
        head,
        flush=True,
    )


def jobs():
    from campaign import Work

    for i in range(pick.COUNT):
        yield Work(
            f"source-transplant-{i}",
            marker(i),
            (*tap.cap.d.CMD[:-1], "dense_source_apply.py", str(i)),
            (pick.DONE,),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(int(sys.argv[1]))
