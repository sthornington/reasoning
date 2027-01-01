"""Replay every first turn with each source or command length fixed in turn."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_direction as previous
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = previous.ROOT / "requests"
diag = previous.diag
runner, t = diag.runner, diag.t
BASE, FACT, WEB, ONE, TWO, THREE, DATE, RESET = ORDER = (
    "natural",
    "facts",
    "web",
    "one",
    "two",
    "three",
    "date",
    "restore",
)
FACT_TOKEN, WEB_TOKEN = 19267, 1488
POINT = struct.Struct("<9if")
N = 240


def program(kind):
    if kind != runner.TOOLS:
        raise ValueError("Expected native tools")
    text = runner.program(kind)
    for old, new in (
        (
            "    Bridge bridge;",
            r"""
    std::ofstream events(std::string(argv[3])+".events",std::ios::binary | std::ios::trunc);
    Bridge bridge;""",
        ),
        (
            "        std::string prompt(bytes, ' ');",
            r"""
        int arm;
        check(bool(std::cin>>arm) && arm>=0 && arm<8 && bytes>1,"Bad source treatment");
        --bytes;
        std::string prompt(bytes,' ');""",
        ),
        (
            "            best=bridge.choose(p,best);",
            r"""
            check(bridge.mode==4,"Wrong command decoder");
            const auto slot=bridge.slot;
            const auto gate=bridge.decision[24];
            const int natural=bridge.choose(p,best);
            const int positions[]={0,3,4,14,18};
            int treatment=-1;
            if(step==0 && arm>=1 && arm<=6) treatment=(arm==2 || arm==6);
            if(step>0 && arm>=3 && arm<=5 && step<=arm)
                treatment=step==arm ? 22 : positions[step];
            if(step>0 && arm==6 && step<=10)
                treatment=step==10 ? 22 : 4+step;
            if(treatment>=0) {
                bridge.slot=treatment;
                bridge.decision[24]=1;
            }
            int chosen=bridge.choose(p,best);
            bridge.slot=slot;
            bridge.decision[24]=gate;
            check(bridge.choose(p,best)==natural,"Failed to restore source treatment");
            int32_t record[9]={best,natural,chosen,slot,treatment,int(bridge.pick(1)),
                               int(bridge.pick(2)),int(bridge.history.size()),step};
            events.write(reinterpret_cast<const char*>(record),sizeof(record));
            events.write(reinterpret_cast<const char*>(&gate),sizeof(gate));
            check(bool(events),"Missing source events");
            best=chosen;""",
        ),
    ):
        if text.count(old) != 1:
            raise ValueError("Unexpected tool program")
        text = text.replace(old, new)
    return text


backend = isolated(runner.base.base)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT, program
native = backend.native(runner.TOOLS)


def marker(c):
    if c not in previous.f.cap.CUTS:
        raise ValueError("Unknown cut")
    return ROOT / c / "complete.json"


def batch(c, a):
    if a not in ORDER:
        raise ValueError("Unknown intervention")
    return marker(c).parent / (a + ".bin")


@cache
def cases(c):
    z = previous.sessions.engine.stage(c)
    observed = z.checked(previous.FIT)[4]
    cat = read(z.s.g.h.x.h.SNAPSHOT)
    inputs, labels, baseline = [], [], []
    for k, b in z.s.PANELS:
        qs = b.panel()
        ids, items, *_ = z.collect(z.batches(previous.FIT, k, 0), len(qs))
        if [r[0] for r in items] != observed[k][: len(qs)]:
            raise ValueError("Inconsistent reference")
        for q, x, item in zip(qs, ids, items, strict=True):
            inputs.append(
                list(z.s.s.mac_core.render(*b.render(q, [], cat, b.book)).encode())
            )
            labels.append((k, q["need"], q["name"], q["month"]))
            baseline.append((x, item))
    if len(inputs) != N or len({tuple(x) for x in inputs}) != N:
        raise ValueError("Missing opening history")
    return inputs, labels, baseline


def config(c):
    previous.checked(c)
    return {
        "script": checksum(SCRIPT),
        "arm": previous.FIT,
        "runner": native.built(),
        "cut": c,
        "source": read(previous.sessions.engine.stage(c).marker(previous.FIT))[
            "digest"
        ],
        "head": checksum(previous.head(c, previous.FIT)),
        "inputs": digest(cases(c)),
    }


def schedule(a):
    index = ORDER.index(a)
    if a in (BASE, RESET):
        return ()
    if a in (FACT, WEB):
        return (int(a == WEB),)
    if a == DATE:
        return (1, *range(5, 14), 22)
    return (*((0, 3, 4, 14, 18)[:index]), 22)


def validate(event, i, seq, token, plan):
    base, natural, chosen, slot, override, name, month, n, j, gate = event
    expected = plan[i] if i < len(plan) else -1
    if (
        i != j
        or len(seq) != n
        or chosen != token
        or override != expected
        or not math.isfinite(gate)
        or not -1 <= slot <= 22
        or any(not 0 <= v < 131072 for v in (base, natural, chosen))
        or any(not 0 <= p < n for p in (name, month))
    ):
        raise ValueError("Inconsistent source events")
    if override == -1:
        if natural != chosen:
            raise ValueError("Unexpected token intervention")
        return
    fixed = {0: FACT_TOKEN, 1: WEB_TOKEN, 3: 4061, 5: 34112, 6: 1032, 22: 2}
    if override in fixed:
        candidate = fixed[override]
    else:
        position = (
            name + (4, 14, 18).index(override)
            if override in (4, 14, 18)
            else month + override - 7
        )
        candidate = seq[position] if position < n else base
    if chosen not in (candidate, base):
        raise ValueError("Unexplained copy")


def parse(c, a):
    z = previous.sessions.engine.stage(c)
    path = batch(c, a)
    ids, replies, sec, rss = z.collect(path, N)
    log = iter(POINT.iter_unpack(path.with_suffix(".events").read_bytes()))
    traces = []
    plan = schedule(a)
    for i in [*range(N), *z.b.d.source.repeats(N)]:
        trace = []
        seq = list(ids[i])
        for j, token in enumerate(replies[i][0]):
            event = next(log, None)
            if event is None:
                raise ValueError("Incomplete intervention")
            validate(event, j, seq, token, plan)
            seq.append(token)
            trace.append(event)
        traces.append(trace)
    if next(log, None) is not None or traces[N:] != [
        traces[i] for i in z.b.d.source.repeats(N)
    ]:
        raise ValueError("Unstable intervention")
    return ids, replies, traces[:N], sec, rss


def checked(c, file=None):
    doc = previous.f.STORE.load(file or marker(c), config(c))
    result = {}
    for a in ORDER:
        if diag.hashes(batch(c, a)) != doc[a]:
            raise ValueError("Changed source trace")
        item = parse(c, a)
        if a == BASE:
            if list(zip(item[0], item[1], strict=True)) != cases(c)[2]:
                raise ValueError("Did not reproduce unassisted requests")
        else:
            if item[0] != result[BASE][0]:
                raise ValueError("Input drift")
            for trace, old in zip(item[2], result[BASE][2], strict=True):
                x, y = trace[0], old[0]
                if x[:2] + x[3:4] + x[5:] != y[:2] + y[3:4] + y[5:]:
                    raise ValueError("Source intervention altered initial state")
            if a == RESET and item[:3] != result[BASE][:3]:
                raise ValueError("Restoration drift")
        result[a] = item
    return result


def run(c):
    cfg = config(c)
    marker(c).parent.mkdir(exist_ok=True, parents=True)
    seq = cases(c)[0]
    z = previous.sessions.engine.stage(c)
    seq = seq + [seq[i] for i in z.b.d.source.repeats(N)]
    engine = previous.layout.trial.logic.physical.engine()
    doc = {}
    with engine.active(c):
        n, ref, files, _ = engine.deployment(c)
        verify = t.t.c.tr.r.t.a.verify
        for i, a in enumerate(ORDER):
            path = batch(c, a)
            verify(ref, files)
            prepare_student([SCRIPT.name])
            tmp, _ = t.t.execute(
                n,
                files,
                [[i, *x] for x in seq],
                native.EXE,
                path,
                previous.head(c, previous.FIT),
            )
            verify(ref, files)
            for suffix in (".ids", ".events"):
                Path(str(tmp) + suffix).replace(path.with_suffix(suffix))
            tmp.replace(path)
            parse(c, a)
            doc[a] = diag.hashes(path)
            print("Checked first requests", a, flush=True)
    previous.f.STORE.save(marker(c), cfg, doc, lambda f: checked(c, f))


def build_job():
    from campaign import Work

    return Work(
        "requests-build",
        native.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (runner.native(runner.TOOLS).BUILD,),
    )


def job(c):
    from campaign import Work

    return Work(
        "requests-probe-" + c,
        marker(c),
        (
            *previous.f.cap.twin.job(previous.f.cap.twin.CUTS[0]).command[:-2],
            SCRIPT.name,
            c,
        ),
        (native.BUILD, previous.sessions.engine.marker(c)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
            print("Source controls compiled")
        else:
            run(sys.argv[1])
