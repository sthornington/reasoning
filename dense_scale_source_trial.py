"""Replay real prompts with all subsets of a four-part layer 22 exchange."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_evidence_states as states
import dense_scale_source_native as native
import mac_core
from binding_portable import checksum
from dense_route_audit import g
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
f = native.fit
w = f.w
ROOT = native.ROOT
MATCHED, SEARCH, ARITH = "matched", "search", "arithmetic"
MODES = MATCHED, SEARCH, ARITH
PAIRS = {f.GUIDE: f.ZERO, f.SAFE: f.GUIDE}
SOURCES = (states.WORDS[states.FACT][0], states.WORDS[states.WEB][0])
REC = struct.Struct("<4f")
STRIDE = 16 * REC.size


def marker(mode, dest):
    if mode not in MODES or dest not in PAIRS:
        raise ValueError("Unexpected exchange")
    return ROOT / (mode + "-" + dest + ".json")


def row(pair, ids=(), text=""):
    raw = list(text.encode("ascii"))
    if not raw and not ids:
        raise ValueError("Empty request")
    if ids and (ids[:2] != [1, 17] or ids.count(3) != 1 or ids.count(4) != 1):
        raise ValueError("Bad prefix")
    return [*pair, len(ids), *ids, len(raw), *raw]


def searches():
    cat = read(g.h.x.h.SNAPSHOT)
    for name, bench in (("Search A", g.t.task), ("Search B", g)):
        for q in bench.panel():
            if q["need"] == "read":
                continue
            source = g.e.NEEDS[q["need"]][0]
            key = name, (q["name"], q["condition"], q["above"])
            yield key, source, mac_core.render(*bench.render(q, [], cat))


def matched():
    seq = states.checked()
    for i, q in enumerate(states.panel()):
        if i < states.HALF or not q["contrast"] or i % 8 > 2:
            continue
        ids, gold = seq[i]
        if gold != SOURCES[int(i % 8 == 2)]:
            raise ValueError("Unexpected lookup")
        yield row(SOURCES, ids, mac_core.render(q["system"], q["user"]))


def arithmetic():
    seen = set()
    qs = w.joined()[0]
    for i, ids, axis, _ in f.v.sample(f.p.TEST):
        q = qs[i]
        panel = w.PANELS[i // w.N]
        key = panel, q.group, q.code
        if key in seen:
            continue
        seen.add(key)
        yield panel, i, q.answer in ("A", "YES"), row(f.p.n.PAIRS[axis], ids)


@cache
def inputs(mode):
    if mode == MATCHED:
        seq = list(matched())
        n = 72
    elif mode == SEARCH:
        seq = [row(SOURCES, text=text) for _, _, text in searches()]
        n = 192
    elif mode == ARITH:
        seq = [x[-1] for x in arithmetic()]
        n = 96
    else:
        raise ValueError("Unexpected mode")
    if len(seq) != n or len({tuple(x) for x in seq}) != n:
        raise ValueError("Wrong sample")
    return seq


def repeats(n):
    return list(range(0, n, 24))


def config(mode, dest):
    marker(mode, dest)
    return {
        "driver": checksum(SCRIPT),
        "program": native.checked(),
        "inputs": digest(inputs(mode)),
        "export": read(f.READY)["digest"],
        "files": [f.deployment(k)[1] for k in (PAIRS[dest], dest)],
        "mode": mode,
        "to": dest,
        "renderer": checksum(Path(mac_core.__file__)),
    }


def unpack(blob, seq):
    n = len(seq)
    dup = repeats(n)
    if len(blob) != STRIDE * (n + len(dup)):
        raise ValueError("Short exchange")
    for j, i in enumerate(dup, n):
        if blob[i * STRIDE : (i + 1) * STRIDE] != blob[j * STRIDE : (j + 1) * STRIDE]:
            raise ValueError("Replay drift")
    for i, v in enumerate(seq):
        offers = v[:2]
        scores = []
        for k in range(16):
            a, b, winner, top = REC.unpack_from(blob, i * STRIDE + k * REC.size)
            if not (
                all(math.isfinite(t) for t in (a, b, winner, top))
                and winner.is_integer()
                and 0 <= winner < 131072
                and max(a, b) <= top
            ):
                raise ValueError("Invalid winning score")
            if winner in offers and (a, b)[offers.index(winner)] != top:
                raise ValueError("Inconsistent winner")
            scores.append((a - b, int(winner)))
        yield scores


def checked(mode, dest, file=None):
    path = marker(mode, dest)
    doc = f.j.c.load(file or path, config(mode, dest))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed exchange")
    return list(unpack(raw.read_bytes(), inputs(mode)))


def run(mode, dest):
    path = marker(mode, dest)
    if path.exists():
        return checked(mode, dest)
    cfg = config(mode, dest)
    width, ref, paths = f.deployment(PAIRS[dest])
    other, ref2, pair = f.deployment(dest)
    if width != other or paths[0] != pair[0] or ref["adapter"] == ref2["adapter"]:
        raise ValueError("Expected two different adapters on one backbone")
    seq = inputs(mode)
    verify = f.d.tr.r.t.a.verify
    verify(ref, paths)
    verify(ref2, pair)
    sample = seq + [seq[i] for i in repeats(len(seq))]
    raw, sec = f.v.c.base.native.execute(
        width, paths, sample, native.EXE, path, extra=(pair[1],)
    )
    verify(ref, paths)
    verify(ref2, pair)
    doc = {"sha": checksum(raw), "seconds": sec}
    raw.replace(path.with_suffix(".bin"))
    f.j.c.save(path, cfg, doc, lambda file: checked(mode, dest, file))
    print(
        "Verified all masks and restores",
        mode,
        dest,
        len(seq),
        round(sec, 1),
        flush=True,
    )


def jobs():
    from campaign import Work

    for mode in MODES:
        deps = [native.BUILD, f.READY, states.READY, f.p.marker(f.p.TEST)]
        for dest in PAIRS:
            path = marker(mode, dest)
            yield Work(
                "source-swap-" + mode + "-" + dest,
                path,
                (*f.j.c.d.job().command[:-2], SCRIPT.name, mode, dest),
                tuple(deps),
            )
            deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
