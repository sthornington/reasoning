"""Capture local measurement scores and month-query interventions on matched records."""

import math
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_calendar_write as runner
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
panel = runner.panel
dev = panel.dev
fit = dev.fit
old = fit.cap
z, C, STORE = old.z, old.C, old.STORE
ROOT = panel.ROOT / "capture"
RAW, READY = ROOT / "traces.bin", ROOT / "capture.json"
HEAD = fit.head(C, fit.RETRAIN)
TRAIN = panel.TRAIN
N = TRAIN + 2 * panel.TEST
REPEATS = (0, 1, TRAIN - 1, TRAIN, TRAIN + 3, N - panel.TEST, N - 1)
HEADER = struct.Struct("<6i2f")
FIELD = struct.Struct("<d10f")


@cache
def cases():
    qs = panel.panel(False) + dev.panel() + panel.panel()
    out = [(old.old.ids(q), q) for q in qs]
    if len(out) != N or len({tuple(r[0]) for r in out}) != N:
        raise ValueError("Nonunique histories")
    return out


def program(kind):
    if kind != runner.TOOLS:
        raise ValueError("Expected full histories")
    src = runner.program(kind)
    if src.count("rows<=1440") != 1:
        raise ValueError("Changed native bound")
    src = src.replace("rows<=1440", f"rows=={N + len(REPEATS)}")
    first = src.index("            best=bridge.choose(p,best);")
    stop = src.index("        check(bool(raw)", first)
    return (
        src[:first]
        + """
            check(step==0 && bridge.initial && bridge.timing==45 &&
                  bridge.cache[0].size()==size_t(n) && bridge.cache[1].size()==size_t(n),
                  "Invalid calendar view");
            const auto &w=bridge.fields[1];
            for(size_t d=56;d<60;d++) check(w[d]==0,"Uncleared coefficient");
            auto a=bridge.timeline(bridge.selected),b=bridge.timeline(bridge.selected+1);
            int header[]={n,int(bridge.selected),int(bridge.pick(3)),int(bridge.pick(4)),
                          int(bridge.pick(0)),bridge.slot};
            float gates[]={bridge.decision[23],bridge.decision[24]};
            raw.write(reinterpret_cast<const char*>(header),sizeof(header));
            raw.write(reinterpret_cast<const char*>(gates),sizeof(gates));
            for(int j=0;j<n;++j) {
                double score=0;
                if(j>0) for(size_t i=0;i<28;++i) score+=double(w[i])*bridge.cache[1][j-1][6*i+3];
                if(j+3<n) for(size_t i=0;i<28;++i) score+=double(w[28+i])*bridge.cache[1][j+3][6*i+3];
                raw.write(reinterpret_cast<const char*>(&score),sizeof(score));
                raw.write(reinterpret_cast<const char*>(a[j].data()),sizeof(Bridge::Contact));
                raw.write(reinterpret_cast<const char*>(b[j].data()),sizeof(Bridge::Contact));
                raw.write(reinterpret_cast<const char*>(bridge.values[j].data()),sizeof(float)*2);
            }
            break;
        }
"""
        + src[stop:]
    )


backend = isolated(runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT, SCRIPT, program
native = backend.native(runner.TOOLS)


def config():
    fit.checked()
    return {
        "source": checksum(SCRIPT),
        "runner": checksum(runner.SCRIPT),
        "panel": checksum(panel.SCRIPT),
        "development": read(dev.READY)["digest"],
        "weights": checksum(HEAD),
        "input": digest(cases()),
        "compiled": native.built(),
        "model": z.h.s.w.fit.cap.runner().deployment(C)[1],
    }


def targets(seq, q):
    points = old.old.trace.decimals(seq)
    expected = round(float(q["gold"].split()[-1]) * 10)
    index = q["order"] ^ q["above"]
    date = q["user"].splitlines()[2].split("Sample month ")[1][:7]
    ids = [1045 if s == "-" else 1048 + int(s) for s in date]
    hits = [j for j in range(len(seq)) if seq[j : j + 7] == ids]

    def value(j):
        return 10 * (seq[j] - 1048) + seq[j + 2] - 1048

    if (
        len(points) != 3
        or value(points[0]) != q["cutoff"]
        or value(points[1 + index]) != expected
        or value(points[2 - index]) == expected
        or len(hits) != 2 + q.get("echo", 1)
        or not points[0] < hits[0] < hits[-1] < points[1 + index]
    ):
        raise ValueError("Unaligned date, threshold or value")
    return (hits[0], points[0], points[1 + index], points[2 - index])


@cache
def sequences():
    return [
        list(map(int, t.split()))
        for t in RAW.with_suffix(".ids").read_text().splitlines()
    ]


def parse():
    seqs = sequences()
    before = (
        dev.trial.path(fit.RETRAIN)
        .with_suffix(".ids")
        .read_text()
        .splitlines()[: panel.TEST]
    )
    if (
        len(seqs) != N + len(REPEATS)
        or seqs[N:] != [seqs[i] for i in REPEATS]
        or len(set(map(tuple, seqs))) != N
        or seqs[TRAIN : TRAIN + panel.TEST]
        != [list(map(int, s.split())) for s in before]
    ):
        raise ValueError("Changed calendar histories")
    rows = []
    with RAW.open("rb") as data:
        for i, seq in zip([*range(N), *REPEATS], seqs, strict=True):
            h = HEADER.unpack(data.read(HEADER.size))
            n, month, j, k, card, slot, s, g = h
            if (
                n != len(seq)
                or n >= 488
                or min(month, j, k, card) < 0
                or max(month, j, k, card) >= n
                or slot not in range(3)
                or not math.isfinite(s)
                or not math.isfinite(g)
            ):
                raise ValueError("Invalid pointer")
            raw = data.read(FIELD.size * n)
            if len(raw) != n * FIELD.size:
                raise ValueError("Truncated date trace")
            rows.append((h, targets(seq, cases()[i][1]), raw))
        if any(
            not math.isfinite(v) or v <= 0 for v in struct.unpack("<dd", data.read(16))
        ) or data.read(1):
            raise ValueError("Invalid run duration")
    if rows[N:] != [rows[i] for i in REPEATS]:
        raise ValueError("Unstable activation capture")
    return rows[:N]


stage = isolated(old.old.old)
stage.ROOT, stage.RAW, stage.READY, stage.SCRIPT = ROOT, RAW, READY, SCRIPT
stage.h = SimpleNamespace(HEAD=HEAD, s=z.h.s, jobs=z.h.jobs, fit=fit)
stage.native, stage.config, stage.parse, stage.cases = native, config, parse, cases
stage.REPEATS, stage.N = REPEATS, N
checked = stage.checked


def jobs():
    build, trace = stage.jobs()
    yield replace(build, key="calendar-window-build")
    yield replace(
        trace,
        key="calendar-window-capture",
        requires=(native.BUILD, fit.READY, dev.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
        else:
            stage.run()
