"""Trace the selected record before generation and at each output coordinate."""

import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_binding_fit as edit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

d, t = edit.d, edit.t
prev = d.prev
ROOT = d.ROOT
BUILD = ROOT / "build.json"
SCRIPT = Path(__file__)
N = d.EXAM * 2 + 192 + 384
POINT = struct.Struct("<4i")


def program(mode):
    text = prev.program(mode)
    if mode != t.MAIN:
        return text
    for old, new in (
        ("rows<=1440", "rows<=1500"),
        (
            'check(bool(raw), "Private output unavailable");',
            """std::ofstream trace(std::string(argv[3])+".map", std::ios::binary | std::ios::trunc);
    check(bool(raw) && bool(trace), "Private output unavailable");""",
        ),
        (
            "best=bridge.choose(p,best);",
            """const int original=best;
            best=bridge.choose(p,best);
            int32_t point[]={int(bridge.pick(0)),bridge.slot,
                int(bridge.decision[24]>=0.7f),original};
            trace.write(reinterpret_cast<const char*>(point),sizeof(point));
            check(bool(trace),"Missing selector trace");""",
        ),
    ):
        if text.count(old) != 1:
            raise ValueError("Unexpected decoder shape")
        text = text.replace(old, new)
    return text


@cache
def inputs():
    seq = (
        [x for x, _ in d.checked()["rows"][d.TRAIN :]]
        + t.inputs()[:192]
        + t.inputs()[840:]
    )
    if (
        len(seq) != N
        or len(set(map(tuple, seq))) != N
        or set(map(tuple, seq)) & set(map(tuple, edit.trace.training()))
        or N + len(t.b.d.source.repeats(N)) > 1500
        or max(map(len, seq)) >= 488
    ):
        raise ValueError("Overlapping or excessive generation contexts")
    return seq


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "arm": arm,
        "runner": stage().built(),
        "fit": read(edit.READY)["digest"],
        "file": edit.checked()["files"][edit.BASE if arm == edit.RESET else arm],
        "model": t.base.word.deployment(t.base.word.PLUS)[1],
        "inputs": digest(inputs()),
        "prior": read(prev.r.stage().marker(prev.d.refit.BOTH))["digest"],
    }


def parse_trace(blob, items, seq, repeats):
    if len(items) != len(seq):
        raise ValueError("Incomplete traces")
    records = []
    offset = 0
    for i in [*range(len(items)), *repeats]:
        trace = []
        tokens = items[i][0]
        for step in range(len(tokens)):
            if offset + POINT.size > len(blob):
                raise ValueError("Short trace")
            choice, slot, gate, native = POINT.unpack_from(blob, offset)
            offset += POINT.size
            if (
                not 0 <= choice < len(seq[i]) + step
                or not -1 <= slot < 23
                or gate not in (0, 1)
                or not 0 <= native < 131072
            ):
                raise ValueError("Invalid selector trace")
            if step and choice != trace[-1][0] and choice != len(seq[i]) + step - 1:
                raise ValueError("Pointer moved to an earlier token")
            if (slot < 0 or not gate) and tokens[step] != native:
                raise ValueError("Inactive head changed output")
            trace.append((choice, slot, gate, native))
        records.append(trace)
    if offset != len(blob) or records[len(items) :] != [records[k] for k in repeats]:
        raise ValueError("Nonrepeating or trailing selector state")
    return records[: len(items)]


def checked(arm, file=None):
    p = stage().marker(arm)
    doc = t.j.c.load(file or p, config(arm))
    raw = p.with_suffix(".bin")
    trace = p.with_suffix(".map")
    if (
        checksum(raw) != doc["sha"]
        or checksum(trace) != doc["trace"]
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Changed selector trial")
    items, sec, rss = t.b.parse(raw.read_bytes(), N)
    m = parse_trace(trace.read_bytes(), items, inputs(), t.b.d.source.repeats(N))
    if arm == edit.PRIOR:
        ref = prev.r.checked(prev.d.refit.BOTH)[0]
        if items[-576:] != ref[:192] + ref[-384:]:
            raise ValueError("Instrumented generation differs from earlier model")
    if arm == edit.BASE and items[-384:] != prev.checked(edit.span.BOTH)[0][-384:]:
        raise ValueError("Different reference after tracing")
    if arm == edit.RESET and (items, m) != checked(edit.BASE)[:2]:
        raise ValueError("Restoration changed outputs or addresses")
    return items, m, sec, rss


@cache
def stage():
    z = t.f.p.tr.trial.isolate(t)
    z.ROOT, z.BUILD, z.e, z.program = ROOT, BUILD, edit, program
    spec, built = z.spec, z.built
    z.spec = lambda: {
        **spec(),
        "instrument": checksum(SCRIPT),
        "previous": prev.stage().built(),
    }
    z.built = lambda file=BUILD: built(file)
    return z


def run(arm):
    p = stage().marker(arm)
    if p.is_file():
        return checked(arm)
    cfg = config(arm)
    n, ref, files, _ = t.base.word.deployment(t.base.word.PLUS)
    verify = t.t.c.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs()
    tmp, sec = t.t.execute(
        n,
        files,
        seq + [seq[k] for k in t.b.d.source.repeats(N)],
        stage().binary(t.MAIN),
        p,
        edit.path(arm),
    )
    verify(ref, files)
    trace = Path(str(tmp) + ".map")
    doc = {"sha": checksum(tmp), "trace": checksum(trace), "seconds": sec}
    trace.replace(p.with_suffix(".map"))
    tmp.replace(p.with_suffix(".bin"))
    t.j.c.save(p, cfg, doc, lambda file: checked(arm, file))
    print("Verified traced replies", arm, N, round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "binding-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (prev.BUILD, d.READY),
    )
    deps = [BUILD, edit.READY, prev.r.stage().marker(prev.d.refit.RESET)]
    for arm in edit.ORDER:
        if arm == edit.BASE:
            deps.append(prev.stage().marker(edit.span.RESET))
        p = stage().marker(arm)
        yield Work(
            "binding-card-" + arm,
            p,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(p)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            stage().build()
        else:
            run(sys.argv[1])
