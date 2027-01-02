"""Trace source selection and date binding after autonomous catalog calls."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_key_stop_trial as parent
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
s = parent.s
fit = parent.fit
A, C = fit.ALIGN, fit.C
ROOT = fit.ROOT / "followup"
READY = ROOT / "verified.json"
N = 119
BASE, WEB, MASK, SHAM, SPAN, LAST, FIRST, RESET = ORDER = (
    "natural",
    "web",
    "command",
    "verb",
    "dates",
    "last",
    "first",
    "restore",
)
POINT = struct.Struct("<15if")
HEAD = fit.head(C, A)
RUNNER = s.RUNNER


def dates(ids):
    return [
        j
        for j in range(len(ids) - 6)
        if ids[j + 4] == 1045
        and all(1048 <= ids[j + k] <= 1057 for k in (0, 1, 2, 3, 5, 6))
    ]


def position(ids):
    hits = [j for j in range(len(ids) - 1) if ids[j : j + 2] == [19267, 4061]]
    if len(hits) != 2 or hits[-1] + 4 >= len(ids):
        raise ValueError("Expected instructions and one previous command")
    return hits[-1]


def key_ids(month):
    if len(month) != 7 or month[4] != "-":
        raise ValueError("Unexpected date key")
    return [1045 if ch == "-" else 1048 + int(ch) for ch in month]


@cache
def cases():
    z = parent.stage.stage(parent.TOOLS)
    doc = parent.checked(parent.TOOLS, A)[2]
    cat = read(z.s.g.h.x.h.SNAPSHOT)
    out = []
    for tag, b in z.s.PANELS:
        qs = b.panel()
        rows = doc[tag]["rows"]
        active = [i for i, r in enumerate(rows) if len(r["actions"]) > 1]
        ids, raw, *_ = z.collect(z.batches(A, tag, 1), len(active))
        for i, x, reply in zip(active, ids, raw, strict=True):
            q = qs[i]
            history = [rows[i]["actions"][0][:2]]
            if q["need"] not in ("catalog", "both") or history[0] != [
                "facts",
                q["name"],
            ]:
                continue
            prompt = list(
                z.s.s.mac_core.render(*b.render(q, history, cat, b.book)).encode()
            )
            candidates = dates(x)
            position(x)
            if sum(x[j : j + 7] == key_ids(q["month"]) for j in candidates) != (
                2 if q["need"] == "catalog" else 1
            ):
                raise ValueError("Unexpected repeated evidence")
            out.append((prompt, x, reply, tag, i, q["need"], q["month"]))
    if (
        len(out) != N
        or len({tuple(r[1]) for r in out}) != N
        or sum(r[5] == "both" for r in out) != 80
    ):
        raise ValueError("Incomplete natural follow-ups")
    return out


def program(kind):
    if kind != RUNNER.TOOLS:
        raise ValueError("Expected interactive decoder")
    src = RUNNER.program(kind)
    for before, after in (
        (
            "    Bridge bridge;",
            """
    std::ofstream events(std::string(argv[3])+".events",std::ios::binary|std::ios::trunc);
    Bridge bridge;""",
        ),
        (
            "        std::string prompt(bytes, ' ');",
            """
        int treatment;
        check(bool(std::cin>>treatment) && treatment>=0 && treatment<=7 && bytes>1,"Bad intervention");
        --bytes;
        std::string prompt(bytes,' ');""",
        ),
        (
            "    size_t locate() const {",
            """
    bool calendar(size_t j) const {
        if(j+6>=history.size() || history[j+4]!=1045) return false;
        for(size_t k=0;k<7;k++) if(k!=4 && (history[j+k]<1048 || history[j+k]>1057)) return false;
        return true;
    }
    size_t locate(int skip=-1,bool constrain=false) const {""",
        ),
        (
            "        double high=0;\n        for(size_t j=1;j<u.size();++j) {",
            """
        double high=constrain ? -1.0e30 : 0;
        for(size_t j=1;j<u.size();++j) {
            if(constrain && !calendar(j)) continue;""",
        ),
        (
            "                    score+=double(relation[k][d])*u[j-k-1][d];",
            """
                    if(skip<0 || int(j-k-1)<skip || int(j-k-1)>skip+1)
                        score+=double(relation[k][d])*u[j-k-1][d];""",
        ),
        (
            "            best=bridge.choose(p,best);",
            """
            if(step==0) {
                check(bridge.mode==4 && bridge.timing==36,"Wrong deployment");
                int pos=-1, left=-1, right=-1;
                for(int k=0;k<n-1;++k) {
                    if(ids[k]==19267 && ids[k+1]==4061) pos=k;
                    if(bridge.calendar(k)) {if(left<0) left=k; right=k;}
                }
                check(pos>=0 && left>=0 && right>left,"Missing candidates");
                int loc=int(bridge.selected), slot=bridge.slot, prior=best;
                int normal=bridge.choose(p,prior);
                int mask=bridge.locate(pos+2), sham=bridge.locate(pos), span=bridge.locate(-1,true);
                int choice[]={loc,loc,mask,sham,span,right,left,loc};
                float gate=bridge.decision[24];
                bridge.selected=choice[treatment];
                bridge.slot=treatment==1 ? 1 : bridge.source();
                if(treatment==1) bridge.decision[24]=1;
                best=bridge.choose(p,prior);
                const int record[]={pos,left,right,loc,mask,sham,span,slot,prior,normal,
                    int(bridge.selected),bridge.slot,best,int(bridge.pick(1)),n};
                bridge.decision[24]=gate;
                bridge.selected=loc;
                bridge.slot=slot;
                check(bridge.source()==slot && bridge.choose(p,prior)==normal,"Source rollback failed");
                bridge.selected=choice[treatment];
                events.write(reinterpret_cast<const char*>(record),sizeof(record));
                events.write(reinterpret_cast<const char*>(&gate),sizeof(gate));
                check(bool(events),"Missing address records");
            } else best=bridge.choose(p,best);""",
        ),
    ):
        if src.count(before) != 1:
            raise ValueError("Changed date reader")
        src = src.replace(before, after)
    return src


backend = isolated(RUNNER.backend)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT, program
native = backend.native(RUNNER.TOOLS)


def batch(a):
    if a not in ORDER:
        raise ValueError("Unknown address intervention")
    return ROOT / (a + ".bin")


def validate(x, before, reply, ev, a):
    (
        pos,
        left,
        right,
        loc,
        mask,
        sham,
        span,
        slot,
        prior,
        normal,
        j,
        new,
        first,
        q,
        n,
        gate,
    ) = ev
    pool = dates(x)
    if (
        n != len(x)
        or pos != position(x)
        or len(pool) < 2
        or (left, right) != (pool[0], pool[-1])
        or span not in pool
        or any(not 0 <= k < n for k in (loc, mask, sham, q))
        or slot not in range(3)
        or new not in range(3)
        or not math.isfinite(gate)
        or not 0 <= prior < 131072
        or first != reply[0][0]
        or normal != before[0][0]
        or j != (loc, loc, mask, sham, span, right, left, loc)[ORDER.index(a)]
    ):
        raise ValueError("Inconsistent address replay")
    if a == WEB:
        if new != 1 or first != 1488:
            raise ValueError("Did not force the web operation")
    elif j == loc and (slot != new or reply != before):
        raise ValueError("Unchanged locator altered reply")
    if gate < s.GATE and (normal != prior or (a != WEB and first != prior)):
        raise ValueError("Inactive gate changed source")
    for op, token in ((slot, normal), (new, first)):
        if token != prior and token not in ((19267,), (1488,), (14089, 57445))[op]:
            raise ValueError("Unexplained source token")


def parse(a):
    z = parent.stage.stage(parent.TOOLS)
    ids, raw, sec, rss = z.collect(batch(a), N)
    events = list(POINT.iter_unpack(batch(a).with_suffix(".events").read_bytes()))
    if events[N:] != [events[i] for i in z.b.d.source.repeats(N)]:
        raise ValueError("Nonrepeatable selection")
    for x, reply, ev, (_, orig, old, *_) in zip(
        ids, raw, events[:N], cases(), strict=True
    ):
        if x != orig:
            raise ValueError("Changed second turn")
        validate(x, old, reply, ev, a)
    return raw, events[:N], sec, rss


def config():
    z = parent.stage.stage(parent.TOOLS)
    cfg = z.config(A)
    if (
        cfg["head"] != checksum(HEAD)
        or cfg["model"] != s.w.fit.cap.runner().deployment(C)[1]
    ):
        raise ValueError("Mismatched physical deployment")
    return {
        "program": checksum(SCRIPT),
        "parent": checksum(parent.SCRIPT),
        "source": read(z.marker(A))["digest"],
        "examples": digest(cases()),
        "model": cfg["model"],
        "head": cfg["head"],
        "native": native.built(),
    }


@cache
def checked(file=None):
    doc = fit.STORE.load(file or READY, config())
    if set(doc) != set(ORDER):
        raise ValueError("Missing arm")
    out = {}
    for a in ORDER:
        if doc[a] != s.old.diag.hashes(batch(a)):
            raise ValueError("Changed action trace")
        out[a] = parse(a)
        for ev, prior in zip(out[a][1], out[BASE][1], strict=True):
            if ev[:10] + ev[13:] != prior[:10] + prior[13:]:
                raise ValueError("Changed input activations")
    if out[BASE][:2] != out[RESET][:2]:
        raise ValueError("Unstable rollback")
    return out


def run():
    if READY.exists():
        return checked()
    cfg = config()
    seq = [r[0] for r in cases()]
    seq += [seq[i] for i in parent.stage.stage(parent.TOOLS).b.d.source.repeats(N)]
    engine = s.w.fit.cap.runner()
    doc = {}
    with engine.active(C):
        n, ref, files, _ = engine.deployment(C)
        verify = s.old.t.t.c.tr.r.t.a.verify
        for i, a in enumerate(ORDER):
            verify(ref, files)
            dest = batch(a)
            prepare_student([SCRIPT.name])
            tmp, _ = s.old.t.t.execute(
                n, files, [[i, *x] for x in seq], native.EXE, dest, HEAD
            )
            verify(ref, files)
            for suffix in (".ids", ".events"):
                Path(str(tmp) + suffix).replace(dest.with_suffix(suffix))
            tmp.replace(dest)
            parse(a)
            doc[a] = s.old.diag.hashes(dest)
            print("Replayed verified catalog returns", a, flush=True)
    fit.STORE.save(READY, cfg, doc, lambda file: checked(file))


def jobs():
    from campaign import Work

    build = s.build_job()
    yield Work(
        "catalog-handoff-build",
        native.BUILD,
        (*build.command[:-2], SCRIPT.name, "build"),
        build.requires,
    )
    yield Work(
        "catalog-handoff-trace",
        READY,
        (*s.job(C).command[:-2], SCRIPT.name, "run"),
        (native.BUILD, parent.marker(parent.TOOLS, A)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
        else:
            run()
