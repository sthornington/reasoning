"""Intervene on answer timing with complete histories, without supplying any reply tokens."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_command_trial as trial
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit, probe = trial.fit, trial.prior
runner, t = probe.runner, probe.t
ROOT = fit.ROOT / "answer-steps"
BASE, OPEN, STEP, BOTH, NEG, RESET = ORDER = (
    "natural",
    "detector",
    "steps",
    "both",
    "negate",
    "restore",
)
N = 240
POINT = struct.Struct("<12i2f")
YES, NO = 57445, 14089
backend = isolated(runner.base.base)
backend.ROOT, backend.SCRIPT = ROOT, SCRIPT


def program(kind):
    if kind != runner.TOOLS:
        raise ValueError("Expected native tool tokenizer")
    src = runner.program(kind)
    for old, new in (
        (
            "    Bridge bridge;",
            r"""
    std::ofstream events(std::string(argv[3])+".events",std::ios::binary | std::ios::trunc);
    check(bool(events),"Missing answer path");
    Bridge bridge;""",
        ),
        (
            "        std::string prompt(bytes, ' ');",
            r"""
        int arm;
        check(bool(std::cin>>arm) && arm>=0 && arm<6 && bytes>1,"Bad experiment arm");
        --bytes;
        std::string prompt(bytes, ' ');""",
        ),
        (
            "            best=bridge.choose(p,best);",
            r"""
            check(bridge.mode==4,"Unexpected comparison mode");
            const int slot=bridge.slot;
            const float detect=bridge.decision[24], direction=bridge.decision[23];
            const int plain=bridge.choose(p,best);
            int32_t event[12]={best,plain,plain,plain,plain,plain,slot,
                int(bridge.pick(0)),int(bridge.pick(1)),int(bridge.pick(3)),int(bridge.pick(4)),0};
            if(step<10) {
                bridge.decision[24]=1;
                event[2]=bridge.choose(p,best);
                bridge.slot=step==0 ? 2 : step+13;
                event[4]=bridge.choose(p,best);
                if(step==0) bridge.decision[23]=-direction;
                event[5]=bridge.choose(p,best);
                bridge.decision[23]=direction;
                bridge.decision[24]=detect;
                event[3]=bridge.choose(p,best);
                bridge.slot=slot;
            }
            check(bridge.choose(p,best)==plain,"Answer intervention did not restore");
            best=event[arm==5 ? 1 : arm+1];
            event[11]=best;
            float signals[2]={detect,direction};
            events.write(reinterpret_cast<const char*>(event),sizeof(event));
            events.write(reinterpret_cast<const char*>(signals),sizeof(signals));
            check(bool(events),"Missing intervention record");""",
        ),
    ):
        if src.count(old) != 1:
            raise ValueError("Unexpected decoder layout")
        src = src.replace(old, new)
    return src


backend.program = program
native = backend.native(runner.TOOLS)


def marker(c):
    if c not in fit.cap.CUTS:
        raise ValueError("Unknown physical file")
    return ROOT / c / "checked.json"


def batch(c, arm):
    return marker(c).parent / (arm + ".bin")


@cache
def cases(c):
    z = trial.engine.stage(c)
    e = z.s.g.e
    cat = read(z.s.g.h.x.h.SNAPSHOT)
    sessions = z.checked(fit.BOTH)[2]
    seq, gold, replay = [], [], {}
    for key, bench in z.s.PANELS:
        qs = bench.panel()
        wanted = []
        offset = len(seq)
        for q in qs:
            required = [[kind, e.keys(q)[kind]] for kind in e.NEEDS[q["need"]]]
            request = bench.render(q, required, cat, bench.book)
            seq.append(list(z.s.s.mac_core.render(*request).encode()))
            mag = cat[q["month"]]["magnitude"]
            gold.append((q["need"], e.target(q, cat), q["card"], mag))
            wanted.append(required)
        active = list(range(len(qs)))
        acts = [x["actions"] for x in sessions[key]["rows"]]
        for step in range(len(sessions[key]["records"])):
            ids, replies, *_ = z.collect(z.batches(fit.BOTH, key, step), len(active))
            for i, tokens, item in zip(active, ids, replies, strict=True):
                if [r[:2] for r in acts[i][:step]] == wanted[i]:
                    replay[offset + i] = (tokens, item)
            active = [i for i in active if acts[i][step][0] in ("web", "facts")]
    if (
        len(seq) != N
        or len(set(map(tuple, seq))) != N
        or sum(g[0] == "read" for g in gold) != 48
        or any(i not in replay for i, g in enumerate(gold) if g[0] == "read")
    ):
        raise ValueError("Incomplete tool history panel")
    return seq, gold, replay


def config(c):
    fit.checked(c)
    return {
        "source": checksum(SCRIPT),
        "runner": native.built(),
        "student": read(trial.logic.physical.export.READY)["digest"],
        "head": checksum(fit.head(c, fit.BOTH)),
        "sessions": read(trial.engine.stage(c).marker(fit.BOTH))["digest"],
        "requests": digest(cases(c)[:2]),
        "cut": c,
    }


def validate(r, arm, step, length, emitted):
    (
        base,
        plain,
        opened,
        timed,
        both,
        neg,
        slot,
        card,
        name,
        threshold,
        value,
        out,
        detect,
        direction,
    ) = r
    enabled = detect >= probe.DETECT
    if (
        not all(math.isfinite(v) for v in (detect, direction))
        or any(not 0 <= v < 131072 for v in r[:6])
        or not -1 <= slot < 23
        or any(not 0 <= p < length for p in (card, name, threshold, value))
        or out != emitted
        or emitted != r[1 if arm == RESET else ORDER.index(arm) + 1]
        or (step >= 10 and any(v != plain for v in r[2:6]))
        or (
            step < 10
            and (
                plain != (opened if enabled else base)
                or timed != (both if enabled else base)
                or (slot < 0 and opened != base)
            )
        )
        or (step > 0 and neg != both)
        or (step == 0 and (both not in (base, YES, NO) or neg not in (base, YES, NO)))
    ):
        raise ValueError("Inconsistent per-token intervention")


def parse(path, arm, z):
    ids, replies, sec, rss = z.collect(path, N)
    raw = path.with_suffix(".events").read_bytes()
    records = iter(POINT.iter_unpack(raw))
    traces = []
    for i in [*range(N), *z.b.d.source.repeats(N)]:
        trace = []
        for j, token in enumerate(replies[i][0]):
            r = next(records, None)
            if r is None:
                raise ValueError("Missing intervention")
            validate(r, arm, j, len(ids[i]) + j, token)
            trace.append(r)
        traces.append(trace)
    if next(records, None) is not None or traces[N:] != [
        traces[i] for i in z.b.d.source.repeats(N)
    ]:
        raise ValueError("Unstable answer steps")
    return ids, replies, traces[:N], sec, rss


def hashes(path):
    return [checksum(path.with_suffix(s)) for s in (".bin", ".ids", ".events")]


def checked(c, file=None):
    doc = t.j.c.load(file or marker(c), config(c))
    replay = cases(c)[2]
    data = {}
    for arm in ORDER:
        path = batch(c, arm)
        if doc[arm] != hashes(path):
            raise ValueError("Altered reply or activation")
        item = parse(path, arm, trial.engine.stage(c))
        ids, replies, traces = item[:3]
        if arm == BASE:
            if any((ids[i], replies[i]) != saved for i, saved in replay.items()):
                raise ValueError("Unassisted turn was not reproduced")
        else:
            prev = data[BASE]
            if ids != prev[0] or any(
                a[0][:11] + a[0][12:] != b[0][:11] + b[0][12:]
                for a, b in zip(traces, prev[2], strict=True)
            ):
                raise ValueError("Intervention changed the initial state")
            if arm == RESET and item[:3] != prev[:3]:
                raise ValueError("Failed answer rollback")
        data[arm] = item
    return data


def run(c):
    marker(c).parent.mkdir(exist_ok=True, parents=True)
    cfg = config(c)
    seq = cases(c)[0]
    z = trial.engine.stage(c)
    repeated = seq + [seq[i] for i in z.b.d.source.repeats(N)]
    doc = {}
    with trial.logic.physical.engine().active(c):
        n, ref, files, _ = trial.logic.physical.engine().deployment(c)
        verify = t.t.c.tr.r.t.a.verify
        for k, arm in enumerate(ORDER):
            path = batch(c, arm)
            verify(ref, files)
            prepare_student([SCRIPT.name])
            tmp, _ = t.t.execute(
                n,
                files,
                [[k, *x] for x in repeated],
                native.EXE,
                path,
                fit.head(c, fit.BOTH),
            )
            verify(ref, files)
            for suffix in (".ids", ".events"):
                Path(str(tmp) + suffix).replace(path.with_suffix(suffix))
            tmp.replace(path)
            item = parse(path, arm, z)
            doc[arm] = hashes(path)
            print(
                "Validated", arm, N, "complete histories", round(item[3], 2), flush=True
            )
    t.j.c.save(marker(c), cfg, doc, lambda f: checked(c, f))
    print("Restored complete histories", c, flush=True)


def build_job():
    from campaign import Work

    return Work(
        "answer-steps-build",
        native.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (runner.native(runner.TOOLS).BUILD,),
    )


def job(c):
    from campaign import Work

    return Work(
        "answer-steps-" + c,
        marker(c),
        (*fit.cap.twin.job(fit.cap.twin.CUTS[0]).command[:-2], SCRIPT.name, c),
        (native.BUILD, trial.engine.marker(c)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
            print("Answer step controls compiled", flush=True)
        else:
            run(sys.argv[1])
