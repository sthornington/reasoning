"""Trace an incomplete catalog command and intervene only at a natural stop."""

import math
import struct
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_exchange_source as source
import dense_three_pair_trial as pair
import dense_three_request_probe as old
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
w = pair.w
ROOT = w.ROOT / "catalog"
RUNNER = pair.m.old.fit
BIG, SMALL = CUTS = w.BIG, w.SMALL
BASE, SECOND, THIRD, BOTH, RESET = ORDER = (
    "natural",
    "second",
    "third",
    "both",
    "restore",
)
BITS = dict(zip(ORDER, (0, 1, 2, 3, 0), strict=True))
N = old.N
POINT = struct.Struct("<10i8f")
GATE = struct.unpack("<f", struct.pack("<f", 0.7))[0]
THRESHOLD = struct.unpack("<f", struct.pack("<f", 0.35))[0]


def program(kind):
    if kind != RUNNER.TOOLS:
        raise ValueError("Expected tool generation")
    src = RUNNER.program(kind)
    for before, after in (
        (
            "    Bridge bridge;",
            """
    std::ofstream events(std::string(argv[3])+".events",std::ios::binary | std::ios::trunc);
    Bridge bridge;""",
        ),
        (
            "        std::string prompt(bytes, ' ');",
            """
        int bits;
        check(bool(std::cin>>bits) && bits>=0 && bits<=3 && bytes>1,"Bad stop intervention");
        --bytes;
        std::string prompt(bytes,' ');""",
        ),
        (
            "            best=bridge.choose(p,best);",
            """
            const int slot=bridge.slot, prior=best;
            const float gate=bridge.decision[24];
            const int natural=bridge.choose(p,prior);
            const size_t name=bridge.pick(1);
            const bool test=(step==3 || step==4) && reply[0]==19267 && natural==2;
            int candidate=-1,forced=natural,used=0;
            if(test) {
                const size_t pos=name+step-2;
                if(pos<bridge.history.size()) candidate=bridge.history[pos];
                bridge.slot=step==3 ? 14 : 18;
                bridge.decision[24]=1;
                forced=bridge.choose(p,prior);
                bridge.decision[24]=gate;
                bridge.slot=slot;
                check(bridge.choose(p,prior)==natural,"Failed restoration");
                used=(bits & (step==3 ? 1 : 2))!=0;
            }
            best=used ? forced : natural;
            int record[]={prior,natural,candidate,forced,best,slot,int(name),step,
                          int(bridge.history.size()),used};
            const auto &d=bridge.decision;
            float measures[]={gate,d[14],d[18],d[22],p[prior],p[2],
                              candidate<0 ? 0.0f : p[candidate],
                              *std::max_element(d.begin()+3,d.begin()+23)};
            events.write(reinterpret_cast<char*>(record),sizeof(record));
            events.write(reinterpret_cast<char*>(measures),sizeof(measures));
            check(bool(events),"Missing stopping events");""",
        ),
    ):
        if src.count(before) != 1:
            raise ValueError("Changed command decoder")
        src = src.replace(before, after)
    return src


backend = isolated(RUNNER.backend)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT, program
native = backend.native(RUNNER.TOOLS)


def stage(c):
    if c not in CUTS:
        raise ValueError("Unknown cut")
    return pair.stage(pair.TOOLS) if c == SMALL else source.stage(pair.TOOLS)


def arm(c):
    return w.FULL if c == SMALL else w.BASE


def head(c):
    return w.head(SMALL, arm(c))


@cache
def cases(c):
    reader = isolated(old)
    reader.previous = SimpleNamespace(
        sessions=SimpleNamespace(engine=SimpleNamespace(stage=stage)), FIT=arm(c)
    )
    return reader.cases(c)


def marker(c):
    if c not in CUTS:
        raise ValueError("Unknown cut")
    return ROOT / c / "audit.json"


def batch(c, a):
    if a not in ORDER:
        raise ValueError("Unknown arm")
    return marker(c).parent / (a + ".bin")


def config(c):
    z = stage(c)
    cfg = z.config(arm(c))
    ref = w.fit.cap.runner().deployment(c)[1]
    if cfg["head"] != checksum(head(c)) or cfg["model"] != ref:
        raise ValueError("Different source deployment")
    return {
        "script": checksum(SCRIPT),
        "native": native.built(),
        "cut": c,
        "model": ref,
        "head": checksum(head(c)),
        "source": read(z.marker(arm(c)))["digest"],
        "cases": digest(cases(c)),
        "loader": checksum(old.SCRIPT),
    }


def at_stop(seq, step, natural):
    return step in (3, 4) and seq[-step] == old.FACT_TOKEN and natural == 2


def validate(event, seq, step, token, bits):
    prior, natural, candidate, forced, chosen, slot, name, j, n, used = event[:10]
    gate, s2, s3, stop, high, eos, copy, maximum = event[10:]
    if (
        len(seq) != n
        or j != step
        or chosen != token
        or not 0 <= name < n
        or not -1 <= slot <= 22
        or not all(0 <= v < 131072 for v in (prior, natural, chosen, forced))
        or not all(math.isfinite(v) for v in event[10:])
        or high < eos
        or max(s2, s3, stop) > maximum
        or (step > 0 and (slot < 0) != (maximum < THRESHOLD))
        or (
            step > 0
            and slot in (14, 18, 22)
            and {14: s2, 18: s3, 22: stop}[slot] != maximum
        )
    ):
        raise ValueError("Inconsistent operation or logits")
    if step > 0 and (slot < 0 or gate < GATE) and natural != prior:
        raise ValueError("Inactive command changed a token")
    test = at_stop(seq, step, natural)
    active = test and bool(bits & (step - 2))
    if used != int(active) or chosen != (forced if active else natural):
        raise ValueError("Intervention outside a registered stop")
    if not test:
        if candidate != -1 or forced != natural or copy != 0:
            raise ValueError("Unexpected copy intervention")
        return
    pos = name + step - 2
    expected = seq[pos] if pos < len(seq) else -1
    boosted = struct.unpack("<f", struct.pack("<f", copy + 48))[0]
    if (
        candidate != expected
        or (candidate != -1 and high < copy)
        or forced != (candidate if candidate != -1 and boosted > high else prior)
    ):
        raise ValueError("Copy did not use the model's predicted position")


def parse(c, a):
    z = stage(c)
    path = batch(c, a)
    ids, replies, sec, rss = z.collect(path, N)
    events = iter(POINT.iter_unpack(path.with_suffix(".events").read_bytes()))
    repeats = z.b.d.source.repeats(N)
    traces = []
    for i in [*range(N), *repeats]:
        seq = list(ids[i])
        trace = []
        for j, token in enumerate(replies[i][0]):
            ev = next(events, None)
            if ev is None:
                raise ValueError("Truncated intervention")
            validate(ev, seq, j, token, BITS[a])
            seq.append(token)
            trace.append(ev)
        traces.append(trace)
    if next(events, None) is not None or traces[N:] != [traces[i] for i in repeats]:
        raise ValueError("Missing or unstable repeats")
    return ids, replies, traces[:N], sec, rss


def verify_origin(c, parsed):
    ids, replies, traces, *_ = parsed[BASE]
    if (
        list(zip(ids, replies, strict=True)) != cases(c)[2]
        or parsed[RESET][:3] != parsed[BASE][:3]
    ):
        raise ValueError("Unassisted reply or rollback changed")
    for inputs, _, rows, *_ in parsed.values():
        if inputs != ids:
            raise ValueError("Different opening histories")
        for trace, before in zip(rows, traces, strict=True):
            for x, y in zip(trace, before):
                if x[:4] + x[5:9] + x[10:] != y[:4] + y[5:9] + y[10:]:
                    raise ValueError("Changed before intervention")
                if x[4] != y[4]:
                    break
            else:
                if len(trace) != len(before):
                    raise ValueError("Unexpected length change")


@cache
def checked(c, file=None):
    doc = w.fit.STORE.load(file or marker(c), config(c))
    if set(doc) != set(ORDER):
        raise ValueError("Missing intervention")
    out = {}
    for a in ORDER:
        if old.diag.hashes(batch(c, a)) != doc[a]:
            raise ValueError("Unverified file")
        out[a] = parse(c, a)
    verify_origin(c, out)
    return out


def run(c):
    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    marker(c).parent.mkdir(parents=True, exist_ok=True)
    seq = cases(c)[0]
    seq = seq + [seq[i] for i in stage(c).b.d.source.repeats(N)]
    engine = w.fit.cap.runner()
    doc = {}
    with engine.active(c):
        n, ref, files, _ = engine.deployment(c)
        verify = old.t.t.c.tr.r.t.a.verify
        for a in ORDER:
            verify(ref, files)
            dest = batch(c, a)
            prepare_student([SCRIPT.name])
            tmp, _ = old.t.t.execute(
                n, files, [[BITS[a], *x] for x in seq], native.EXE, dest, head(c)
            )
            verify(ref, files)
            for suffix in (".ids", ".events"):
                Path(str(tmp) + suffix).replace(dest.with_suffix(suffix))
            tmp.replace(dest)
            parse(c, a)
            doc[a] = old.diag.hashes(dest)
            print("Verified opening trajectories", c, a, flush=True)
    w.fit.STORE.save(marker(c), cfg, doc, lambda file: checked(c, file))


def build_job():
    from campaign import Work

    return Work(
        "catalog-stop-build",
        native.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (RUNNER.native(RUNNER.TOOLS).BUILD,),
    )


def job(c):
    from campaign import Work

    return Work(
        "catalog-stop-" + c,
        marker(c),
        (*next(pair.jobs(pair.TOOLS)).command[:-3], SCRIPT.name, c),
        (native.BUILD, stage(c).marker(arm(c)), w.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
        else:
            run(sys.argv[1])
