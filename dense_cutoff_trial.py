"""Measure the true effects of positive, neutral and negative cutoff projections."""

import sys
from pathlib import Path

import dense_cutoff_rank as rank
import dense_native_source as native
from binding_portable import checksum
from width_study import read

tap, data, c = rank.tap, rank.data, rank.c
RULES = ("unchanged", "switch", "reflected", "zero", "double")


def marker(arm):
    if arm not in rank.ARMS:
        raise ValueError("Unknown cutoff experiment")
    return rank.ROOT / arm / "result.json"


def config(arm):
    return {
        "study": checksum(Path(__file__)),
        "method": checksum(Path(native.__file__)),
        "ranking": read(rank.DONE)["digest"],
        "rank_config": rank.cfg(),
        "site": rank.checked()[arm],
        "arm": arm,
    }


def checked(arm, path=None):
    doc = c.load(path or marker(arm), config(arm))
    rows = tap.verify(doc["rows"], len(RULES) * data.N)
    if rows[::5] != tap.checked(tap.PEAK)["rows"]:
        raise ValueError("Changed original")
    return {name: rows[i::5] for i, name in enumerate(RULES)}


def patches(bank, out, inputs, layer, head):
    def fetch(i, offset=0):
        base = (i * tap.L + layer) * tap.WIDTH + head * tap.D + offset
        bank.seek(base * 4)
        return native.FMT.unpack(bank.read(native.FMT.size))

    for i, entry in enumerate(inputs):
        alt = i ^ (4 if entry[1] == "same" else 2)
        if inputs[alt][1] != entry[1] or inputs[alt][0] != entry[0]:
            raise ValueError("Wrong matched input")
        for v in native.perturb(fetch(i), fetch(alt), fetch(i, tap.WIDTH - tap.Q)):
            out.write(native.FMT.pack(*v))


def run(arm):
    dest = marker(arm)
    if dest.exists():
        return checked(arm)
    cfg = config(arm)
    layer, head, _ = cfg["site"]
    _, files = tap.setup(tap.PEAK)
    tap.checked(tap.PEAK)
    dest.parent.mkdir(parents=True, exist_ok=True)
    patch = dest.with_suffix(".bin")
    inputs = data.checked()
    with tap.trace(tap.PEAK).open("rb") as bank, patch.open("wb") as out:
        patches(bank, out, inputs, layer, head)
    rows = tap.forward(
        tap.PEAK,
        files,
        dest.with_suffix(".empty"),
        dest.with_suffix(".log"),
        (patch, layer, head),
    )
    c.save(dest, cfg, {"rows": rows}, lambda p: checked(arm, p))
    print("Verified cutoff perturbations and rollback", arm, layer, head, flush=True)


def jobs():
    from campaign import Work

    yield rank.job()
    for arm in rank.ARMS:
        yield Work(
            "cutoff-change-" + arm,
            marker(arm),
            (*tap.cap.d.CMD[:-1], "dense_cutoff_trial.py", arm),
            (rank.DONE,),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
