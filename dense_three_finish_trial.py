"""Native generation after fitting the stop margin from an uncut parent."""

import sys
from pathlib import Path

import dense_three_finish as original
import report_config
from binding_portable import checksum
from skills_probe import digest
from width_study import read

# Reuse each depth validation across arms in this snapshot. Recompute from
# source on exit and keep the other experiment drivers untouched.
isolate = original.j.d.previous.isolate
f = isolate(original)
f.t = isolate(original.t)
f.t.deployment = report_config.configuration(original.t.deployment)
b, c, t, j = f.b, f.c, f.t, f.j
SCRIPT = Path(__file__)


def marker(key, arm):
    if key not in f.CUTS or arm not in f.ORDER:
        raise ValueError("Unknown repair")
    return f.ROOT / (key + "-" + arm + ".json")


def config(key, arm):
    _, ref, _, vector = f.deployment(key, arm)
    return {
        "driver": checksum(SCRIPT),
        "arm": arm,
        "target": key,
        "weights": ref,
        "runner": t.built(),
        "fit": read(f.READY)["digest"],
        "replicate": read(t.marker(key))["digest"],
        "vector": b.checked_files()["vectors"][vector],
        "prefixes": digest(c.test_ids()),
    }


def checked(key, arm, file=None):
    path = marker(key, arm)
    data = j.c.load(file or path, config(key, arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != data["sha"] or not 0 < data["seconds"] < 7200:
        raise ValueError("Invalid model run")
    out = b.parse(raw.read_bytes(), len(c.test_ids()))
    if arm in (f.BASE, f.RESET) and out[0] != t.checked(key)[0]:
        raise ValueError("Changed baseline responses")
    return out


def run(key, arm):
    path = marker(key, arm)
    if path.is_file():
        return checked(key, arm)
    cfg = config(key, arm)
    n, ref, files, vector = f.deployment(key, arm)
    verify = c.tr.r.t.a.verify
    verify(ref, files)
    seq = c.test_ids()
    tmp, sec = t.execute(
        n,
        files,
        seq + [seq[i] for i in b.d.source.repeats(len(seq))],
        t.binary(n),
        path,
        b.vector(vector),
    )
    verify(ref, files)
    doc = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda file: checked(key, arm, file))
    print("Verified stop repair", key, arm, len(seq), round(sec, 1), flush=True)


def jobs(key):
    from campaign import Work

    deps = [f.READY, t.marker(t.RESET)]
    for arm in f.ORDER:
        path = marker(key, arm)
        yield Work(
            "finish-" + key + "-" + arm,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, key, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
