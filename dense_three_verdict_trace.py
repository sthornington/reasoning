"""Trace the learned decision, the competing vocabulary and every emitted token."""

import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_subject_trial as parent
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
f = parent.fit
runner = parent.runner
ROOT = parent.ROOT / "verdict"
ROW = struct.Struct("<10i8f")
LIMIT = 24
N = 768
BASE = f.JOINT


def program(kind):
    src = runner.make(kind, False)
    for old, new in (
        (
            "    int choose(const float *logits,int best) const {",
            """    mutable int proposed=-1;
    int choose(const float *logits,int best) const {
        proposed=-1;""",
        ),
        (
            "        return logits[token]+gain>logits[best] ? token : best;",
            """        proposed=token;
        return logits[token]+gain>logits[best] ? token : best;""",
        ),
        (
            "            best=bridge.choose(p,best);",
            """            int prior=best;
            best=bridge.choose(p,best);
            const int w=bridge.proposed;
            int row[]={prior,w,best,bridge.slot,int(bridge.pick(0)),int(bridge.pick(1)),
                       int(bridge.pick(2)),int(bridge.pick(3)),int(bridge.pick(4)),int(bridge.selected)};
            auto a=bridge.pick(3), b=bridge.pick(4);
            float delta=0;
            if(a+2<bridge.values.size() && b+2<bridge.values.size())
                delta=(bridge.values[b][0]-bridge.values[a][0])+
                      (bridge.values[b+2][1]-bridge.values[a+2][1]);
            float signals[]={bridge.decision[24],bridge.decision[23],delta,p[prior],
                             w<0 ? 0.0f : p[w],bridge.original,
                             float(bridge.route[0]),float(bridge.route[1])};
            raw.write(reinterpret_cast<char*>(row),sizeof(row));
            raw.write(reinterpret_cast<char*>(signals),sizeof(signals));""",
        ),
    ):
        if src.count(old) != 1:
            raise ValueError("Changed decision code")
        src = src.replace(old, new)
    start = src.index("        char text[8192];")
    end = src.index("        check(bool(raw)", start)
    return (
        src[:start]
        + """
        int32_t pad[18]={};
        for(int i=int(reply.size()); i<budget; ++i)
            raw.write(reinterpret_cast<char*>(pad),sizeof(pad));
"""
        + src[end:]
    )


backend = isolated(runner.backend)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT, program
native = backend.native(runner.LOGIC)
stage = isolated(f.d.old)
stage.ROOT, stage.SCRIPT, stage.native = ROOT / "samples", SCRIPT, native
stage.N, stage.STRIDE, stage.REPEATS = N, ROW.size * LIMIT, tuple(range(4, N, 19))
stage.fit = SimpleNamespace(
    cap=f.prior.old.time.cap, checked=f.checked, head=f.head, ROUTE=BASE
)
marker = stage.marker


def check(c, file=None):
    # Integer sentinels such as -1 would look like NaNs to a float-only reader.
    p = marker(c)
    doc = stage.t.j.c.load(file or p, config(c))
    raw = p.with_suffix(".bin")
    if doc["sha"] != checksum(raw) or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed decision sample")
    with raw.open("rb") as stream:
        originals = {}
        for i in range(N):
            payload = stream.read(stage.STRIDE)
            if len(payload) != stage.STRIDE:
                raise ValueError("Short decision sample")
            if i in stage.REPEATS:
                originals[i] = payload
        for i in stage.REPEATS:
            if stream.read(stage.STRIDE) != originals[i]:
                raise ValueError("Different repeated decision")
        sec, kib = stage.t.b.STATS.unpack(stream.read())
        if not 0 < sec < 7200 or not 1 < kib < 128 * 2**20:
            raise ValueError("Invalid decision timing")
    return raw


def inputs():
    return parent.trial.inputs(parent.PANEL)


def config(c):
    return {
        "script": checksum(SCRIPT),
        "native": native.built(),
        "model": read(f.marker(c))["digest"],
        "head": checksum(f.head(c, BASE)),
        "baseline": read(parent.trial.stage(c).marker(parent.PANEL, BASE))["digest"],
    }


def single(v, n):
    top, requested, emitted, slot, *pos = v[:10]
    detect, rule, delta, high, score, *_ = v[10:]
    if (
        not all(map(math.isfinite, v[10:]))
        or not all(0 <= q < n for q in pos)
        or not 0 <= top < 131072
        or not -1 <= slot <= 22
        or not -1 <= requested < 131072
    ):
        raise ValueError("Invalid decision record")
    if slot < 0:
        reason = "unset"
    elif detect < struct.unpack("<f", struct.pack("<f", 0.7))[0]:
        reason = "detector"
    elif requested == -1:
        reason = "position"
    elif emitted != requested:
        reason = "logits"
    else:
        reason = "passed"
    if (reason in ("unset", "detector", "position")) != (requested < 0):
        raise ValueError("Inconsistent candidate")
    if (
        requested >= 0
        and slot == 2
        and (
            max(pos[3:5]) + 2 >= n
            or requested != (57445 if delta * rule > 0 else 14089)
        )
    ):
        raise ValueError("Inconsistent comparison")
    if requested < 0 and reason == "position" and slot == 2 and max(pos[3:5]) + 2 < n:
        raise ValueError("Unexpected missing verdict")
    boosted = struct.unpack("<f", struct.pack("<f", score + 48))[0]
    if emitted != (requested if requested >= 0 and boosted > high else top):
        raise ValueError("Changed output arbitration")
    return reason


def verify_record(data, x, ids, signal):
    if len(data) != stage.STRIDE:
        raise ValueError("Truncated decision record")
    observed = []
    for i, v in enumerate(ROW.iter_unpack(data)):
        if i >= len(ids):
            if any(v):
                raise ValueError("Nonempty padding")
            continue
        if v[2] != ids[i] or (i == 0 and v[15] != signal):
            raise ValueError("Original token or signal changed")
        observed.append((v, single(v, len(x) - 2 + i)))
    if len(observed) != len(ids) or not observed:
        raise ValueError("Unmatched response length")
    return observed


def records(c, file=None):
    path = check(c, file)
    z = parent.trial.stage(c)
    raw, signals, *_ = z.checked(parent.PANEL, BASE)
    with path.open("rb") as stream:
        for x, (ids, _), first in zip(inputs(), raw, signals, strict=True):
            yield verify_record(stream.read(stage.STRIDE), x, ids, first)


def checked(c, file=None):
    if sum(1 for _ in records(c, file)) != N:
        raise ValueError("Missing decisions")
    return marker(c).with_suffix(".bin")


stage.inputs, stage.config, stage.checked = inputs, config, checked


def build():
    from campaign import Work

    return Work(
        "decision-trace-build",
        native.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (runner.native(runner.LOGIC).BUILD,),
    )


def job(c):
    from campaign import Work

    return Work(
        "decision-trace-" + c,
        marker(c),
        (*f.cap.job(c).command[:-2], SCRIPT.name, c),
        (native.BUILD, parent.trial.marker(c)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
        else:
            stage.ROOT.mkdir(exist_ok=True, parents=True)
            stage.run(sys.argv[1])
