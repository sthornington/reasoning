"""Capture subject similarities for matched records with and without a lookup."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_after_catalog as h
import dense_three_request_data as data
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = h.ROOT / "training"
READY, RAW = ROOT / "complete.json", ROOT / "contacts.bin"
TRAIN, N = 432, 648
RUNNER = h.RUNNER
C, STORE = h.C, h.fit.STORE
REPEATS = (0, 1, TRAIN - 2, TRAIN - 1, TRAIN, TRAIN + 1, N - 2, N - 1)


def examples(names):
    render = h.parent.stage.stage(h.parent.TOOLS).s.s.mac_core.render
    out = []
    for held in (False, True):
        seen = set()
        for q in data.questions(names, held):
            if q["kind"] != data.WEB:
                continue
            i = q["index"]
            key = q["subject"], q["width"], i
            if key in seen or q["user"].startswith("In the") != bool(sum(key) % 2):
                continue
            seen.add(key)
            name = names[q["subject"] + data.TRAIN * held][q["width"] - 1]
            lines = q["user"].splitlines()
            if (
                len(lines) != 5
                or not lines[1 + i].startswith(name + " ")
                or q["gold"] != "WEB " + q["dates"][i]
            ):
                raise ValueError("Changed training layout")
            for command in (False, True):
                body = lines[:]
                if command:
                    body.insert(1 + i, "Action FACT " + name)
                prompt = list(render(q["system"], "\n".join(body)).encode())
                out.append((prompt, held, command, i, q["dates"], name))
        if len(out) != (N if held else TRAIN):
            raise ValueError("Missing receipt pair")
    if len({tuple(r[0]) for r in out}) != N or {r[5] for r in out[:TRAIN]} & {
        r[5] for r in out[TRAIN:]
    }:
        raise ValueError("Duplicate or overlapping names")
    return out


@cache
def cases():
    return examples(data.checked()["names"])


def program(kind):
    if kind != RUNNER.TOOLS:
        raise ValueError("Need byte prompts")
    src = RUNNER.program(kind)
    start = src.index("            best=bridge.choose(p,best);")
    stop = src.index("        check(bool(raw)", start)
    return (
        src[:start]
        + """
            check(step==0 && bridge.initial && bridge.mode==4 && bridge.timing==36,
                  "Not the standard date reader");
            const auto u=bridge.contacts();
            check(u.size()==size_t(n) && bridge.locate()==bridge.selected,"Inconsistent activations");
            int record[]={n,int(bridge.pick(1)),int(bridge.selected)};
            raw.write(reinterpret_cast<const char*>(record),sizeof(record));
            raw.write(reinterpret_cast<const char*>(u.data()),n*sizeof(Bridge::Contact));
            break;
        }
"""
        + src[stop:]
    )


backend = isolated(RUNNER.backend)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT, program
native = backend.native(RUNNER.TOOLS)


def config():
    h.fit.checked()
    return {
        "script": checksum(SCRIPT),
        "prior": checksum(h.SCRIPT),
        "data": read(data.READY)["digest"],
        "native": native.built(),
        "prompts": digest(cases()),
        "head": checksum(h.HEAD),
        "body": h.s.w.fit.cap.runner().deployment(C)[1],
    }


def target(seq, months, i):
    wanted = []
    for key in months:
        hits = [j for j in h.dates(seq) if seq[j : j + 7] == h.key_ids(key)]
        if len(hits) != 1:
            raise ValueError("Ambiguous synthetic card")
        wanted.append(hits[0])
    if sorted(set(wanted)) != wanted or len(wanted) != 3:
        raise ValueError("Cards out of order")
    return wanted[i], wanted[(i + 1) % 3]


def parse():
    seqs = [
        list(map(int, line.split()))
        for line in RAW.with_suffix(".ids").read_text().splitlines()
    ]
    if len(seqs) != N + len(REPEATS) or seqs[N:] != [seqs[i] for i in REPEATS]:
        raise ValueError("Missing repeated history")
    rows = []
    with RAW.open("rb") as f:
        for idx, seq in zip([*range(N), *REPEATS], seqs, strict=True):
            n, q, old = struct.unpack("<iii", f.read(12))
            if not (
                len(seq) == n
                and 6 < n < 488
                and seq[:2] == [1, 17]
                and seq[-4:] == [34, 35, 6566, 1058]
                and 0 <= q < n
                and 0 <= old < n
            ):
                raise ValueError("Invalid date state")
            raw = f.read(16 * n)
            if (
                len(raw) != 16 * n
                or raw[q * 16 : (q + 2) * 16] != bytes(16 * min(2, n - q))
                or any(not abs(v) <= 1.00001 for (v,) in struct.iter_unpack("<f", raw))
            ):
                raise ValueError("Invalid similarities")
            _, _, action, i, months, _ = cases()[idx]
            if sum(seq[j : j + 2] == [19267, 4061] for j in range(n)) != 1 + int(
                action
            ):
                raise ValueError("Missing command contrast")
            rows.append((n, q, old, raw, target(seq, months, i)))
        if any(
            not (math.isfinite(z) and z > 0) for z in struct.unpack("<dd", f.read(16))
        ) or f.read(1):
            raise ValueError("Invalid trailer")
    if rows[N:] != [rows[i] for i in REPEATS]:
        raise ValueError("Unstable captures")
    return rows[:N]


def hashes():
    return [checksum(p) for p in (RAW, RAW.with_suffix(".ids"))]


@cache
def checked(file=None):
    if STORE.load(file or READY, config()) != hashes():
        raise ValueError("Changed contact cache")
    return parse()


def run():
    if READY.exists():
        return checked()
    cfg = config()
    seq = [r[0] for r in cases()]
    seq += [seq[i] for i in REPEATS]
    engine = h.s.w.fit.cap.runner()
    with engine.active(C):
        n, ref, files, _ = engine.deployment(C)
        verify = h.s.old.t.t.c.tr.r.t.a.verify
        verify(ref, files)
        prepare_student([SCRIPT.name])
        tmp, _ = h.s.old.t.t.execute(n, files, seq, native.EXE, RAW, h.HEAD)
        verify(ref, files)
        Path(str(tmp) + ".ids").replace(RAW.with_suffix(".ids"))
        tmp.replace(RAW)
    STORE.save(READY, cfg, hashes(), lambda file: checked(file))
    print("Verified paired name contacts", N, flush=True)


def jobs():
    from campaign import Work

    build, trace = h.jobs()
    yield Work(
        "catalog-contact-build",
        native.BUILD,
        (*build.command[:-2], SCRIPT.name, "build"),
        build.requires,
    )
    yield Work(
        "catalog-contact-trace",
        READY,
        (*trace.command[:-2], SCRIPT.name, "run"),
        (native.BUILD, data.READY, h.fit.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
        else:
            run()
