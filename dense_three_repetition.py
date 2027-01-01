"""Cross the action verdict and command continuation directions at fixed cost."""

import sys
from functools import cache
from pathlib import Path

import dense_three_fifth_trial as prior
from binding_portable import checksum
from skills_probe import digest
from width_study import read

card, b, t, j = prior.card, prior.b, prior.t, prior.j
e = card.edit
ROOT = e.ROOT / "repetition"
SCRIPT = Path(__file__)
READY = ROOT / "masks.json"
BASE, RESET = "stack", "restore"
DROP = {
    "noVerdict": (12,),
    "noContinue": (9,),
    "neither": (9, 12),
    "noSource": (10, 11),
}
ORDER = (BASE, *DROP, RESET)
COUNT = 240


def path(arm):
    if arm not in DROP:
        raise ValueError("Unknown mask")
    return ROOT / (arm + ".lora.gguf")


def spec():
    return {
        "driver": checksum(SCRIPT),
        "parent": e.deployment(e.STACK)[1],
        "fit": read(e.READY)["digest"],
        "writer": checksum(Path(e.w.pair.__file__)),
    }


def masked(arrays, arm):
    import numpy as np

    name = "blk.18.ffn_down.weight" + e.w.B
    z = arrays[name].copy()
    columns = DROP[arm]
    if z.shape[1] != 16 or not all(z[:, i].any() for i in range(9, 14)):
        raise ValueError("Unknown rank allocation")
    z[:, columns] = 0
    if tuple(np.flatnonzero(np.any(z != arrays[name], axis=0))) != columns:
        raise ValueError("Wrong columns")
    return {**arrays, name: z}


def verified(file=READY, verify=False):
    doc = j.c.load(file, spec())
    src = e.paths(e.STACK)[1]
    if (
        set(doc) != set(DROP)
        or len(set(doc.values()) | {checksum(src)}) != len(DROP) + 1
    ):
        raise ValueError("Missing independent intervention")
    for arm, sha in doc.items():
        if path(arm).stat().st_size != src.stat().st_size or (
            verify and checksum(path(arm)) != sha
        ):
            raise ValueError("Changed masked file")
    return doc


def deployment(arm):
    if arm not in ORDER:
        raise ValueError("Wrong trial")
    n, ref, files, v = e.deployment(e.STACK)
    if arm in DROP:
        ref = {**ref, "adapter": verified()[arm]}
        files = (files[0], path(arm))
    return n, ref, files, v


def fit():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return verified(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    _, ref, files, _ = deployment(BASE)
    t.c.tr.r.t.a.verify(ref, files)
    gg = bit_tensors.library()

    def arrays(file):
        rd = gg.GGUFReader(str(file))
        if rd.fields["adapter.lora.alpha"].contents() != 2:
            raise ValueError("Unexpected adapter scale")
        return {v.name: v.data.copy() for v in rd.tensors}

    old = arrays(files[1])
    doc = {}
    for arm in DROP:
        new = masked(old, arm)
        e.w.pair.write(gg, path(arm), new)
        actual = arrays(path(arm))
        if new.keys() != actual.keys() or any(
            not np.array_equal(actual[k], v) for k, v in new.items()
        ):
            raise ValueError("Stored mask mismatch")
        doc[arm] = checksum(path(arm))
    j.c.save(READY, cfg, doc, lambda f: verified(f, True))
    print("Checked independent direction masks", flush=True)


def marker(arm):
    if arm not in ORDER:
        raise ValueError("Invalid intervention")
    return ROOT / (arm + ".json")


def earlier():
    return prior.earlier()[:48] + list(range(card.route.COUNT + 1, card.COUNT, 2))


@cache
def inputs():
    old = card.inputs()
    seq = [old[i] for i in earlier()] + [
        prior.reorder(row) + target[:2] for _, row, target in card.cases()
    ]
    if len(seq) != COUNT or len(set(map(tuple, seq))) != COUNT:
        raise ValueError("Bad mask panel")
    return seq


def config(arm):
    _, ref, _, v = deployment(arm)
    return {
        "driver": checksum(SCRIPT),
        "panel": checksum(prior.SCRIPT),
        "arm": arm,
        "base": read(card.marker(e.STACK))["digest"],
        "edit": read(READY)["digest"],
        "weights": ref,
        "runner": t.built(),
        "vector": b.checked_files()["vectors"][v],
        "inputs": digest(inputs()),
        "labels": digest(card.cases()),
    }


def checked(arm, file=None):
    dest = marker(arm)
    doc = j.c.load(file or dest, config(arm))
    raw = dest.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed intervention")
    out = b.parse(raw.read_bytes(), COUNT)
    if arm == BASE:
        old = card.checked(e.STACK)[0]
        if out[0][:144] != [old[i] for i in earlier()]:
            raise ValueError("Baseline mismatch")
    if arm == RESET and out[0] != checked(BASE)[0]:
        raise ValueError("Mask rollback changed tokens")
    return out


def run(arm):
    dest = marker(arm)
    if dest.is_file():
        return checked(arm)
    cfg = config(arm)
    n, ref, files, v = deployment(arm)
    verify = t.c.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs()
    tmp, sec = t.execute(
        n,
        files,
        seq + [seq[i] for i in b.d.source.repeats(COUNT)],
        t.binary(n),
        dest,
        b.vector(v),
    )
    verify(ref, files)
    doc = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(dest.with_suffix(".bin"))
    j.c.save(dest, cfg, doc, lambda f: checked(arm, f))
    print("Verified intervention", arm, round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "repeat-masks",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-repeat"),
        (e.READY,),
    )
    deps = [READY, card.marker(e.STACK)]
    for arm in ORDER:
        dest = marker(arm)
        yield Work(
            "repeat-command-" + arm,
            dest,
            (*j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            fit()
        else:
            run(sys.argv[1])
