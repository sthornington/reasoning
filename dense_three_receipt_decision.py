"""Separate direction from number selection after two successful lookups."""

import math
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipt_trial as z
from dense_action_parent import isolated
from width_study import read

h = z.h
RUNNER = h.RUNNER
SCRIPT = Path(__file__)
ROOT = z.fit.ROOT / "decisions"
READY = ROOT / "verified.json"
N = 80
A = z.fit.RECEIPT
BASE, PLUS, MINUS, THRESHOLD, VALUE, BOTH, HIGH, LOW, RESET = ORDER = (
    "natural",
    "positive",
    "negative",
    "question",
    "observation",
    "numbers",
    "high",
    "low",
    "restore",
)
POINT = struct.Struct("<13i7f")
YES, NO = 57445, 14089


def decimals(x):
    return [
        i
        for i in range(len(x) - 2)
        if x[i + 1] == 1046 and all(1048 <= x[j] <= 1057 for j in (i, i + 2))
    ]


@cache
def cases():
    stage = z.stage.stage(z.TOOLS)
    doc = z.checked(z.TOOLS, A)[2]
    cat = read(stage.s.g.h.x.h.SNAPSHOT)
    data = []
    for tag, b in stage.s.PANELS:
        qs = b.panel()
        rows = doc[tag]["rows"]
        active = [i for i, r in enumerate(rows) if len(r["actions"]) == 3]
        seq, replies, *_ = stage.collect(stage.batches(A, tag, 2), len(active))
        for i, x, reply in zip(active, seq, replies, strict=True):
            q = qs[i]
            history = [v[:2] for v in rows[i]["actions"][:2]]
            if q["need"] != "both" or history != [
                [k, b.e.keys(q)[k]] for k in b.e.NEEDS["both"]
            ]:
                continue
            prompt = list(
                stage.s.s.mac_core.render(*b.render(q, history, cat, b.book)).encode()
            )
            if not decimals(x) or reply[0][0] not in (YES, NO):
                raise ValueError("Missing threshold or decision")
            data.append((prompt, x, reply, tag, i))
    if len(data) != N or len({tuple(x) for _, x, *_ in data}) != N:
        raise ValueError("Changed completed requests")
    return data


def program(kind):
    if kind != RUNNER.TOOLS:
        raise ValueError("Expected autonomous decoder")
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
        check(bool(std::cin>>treatment) && treatment>=0 && treatment<=8 && bytes>1,"Bad comparison");
        --bytes;
        std::string prompt(bytes,' ');""",
        ),
        (
            "    size_t pick(int j) const {",
            """
    int question=-1,observation=-1;
    size_t pick(int j) const {
        if(j==3 && question>=0) return question;
        if(j==4 && observation>=0) return observation;""",
        ),
        (
            "            best=bridge.choose(p,best);",
            """
            if(step==0) {
                check(bridge.timing==36 && bridge.mode==4,"Unexpected comparison");
                int a=bridge.pick(3),b=bridge.pick(4),left=-1,right=-1;
                for(int k=0;k+2<n;++k) {
                    if(ids[k+1]!=1046 || ids[k]<1048 || ids[k]>1057 || ids[k+2]<1048 || ids[k+2]>1057) continue;
                    if(left<0) left=k;
                    right=k;
                }
                check(left>=0,"No decimal");
                if(left==right) right=b;
                auto diff=[&](int i,int j)->float {
                    if(i+2>=n || j+2>=n) return 0;
                    const auto &x=bridge.values;
                    return (x[j][0]-x[i][0])+(x[j+2][1]-x[i+2][1]);
                };
                const int prior=best,normal=bridge.choose(p,best);
                const float dir=bridge.decision[23];
                bridge.question=left;
                bridge.direction();
                const float alternative=bridge.decision[23];
                const bool use_q=treatment==3 || (treatment>=5 && treatment<=7);
                const bool use_v=treatment>=4 && treatment<=7;
                bridge.question=use_q ? left : -1;
                bridge.observation=use_v ? right : -1;
                if(!use_q) bridge.decision[23]=dir;
                if(treatment==1 || treatment==6) bridge.decision[23]=1;
                if(treatment==2 || treatment==7) bridge.decision[23]=-1;
                best=bridge.choose(p,prior);
                int rec[]={a,b,left,right,n,prior,normal,bridge.slot,
                           int(p[57445]+48>p[prior]),int(p[14089]+48>p[prior]),
                           int(bridge.pick(3)),int(bridge.pick(4)),best};
                float scores[]={bridge.decision[24],dir,alternative,diff(a,b),
                                diff(left,b),diff(a,right),diff(left,right)};
                events.write(reinterpret_cast<const char*>(rec),sizeof(rec));
                events.write(reinterpret_cast<const char*>(scores),sizeof(scores));
                bridge.question=bridge.observation=-1;
                bridge.direction();
                check(bool(events) && bridge.decision[23]==dir && bridge.choose(p,prior)==normal,
                      "Failed comparison rollback");
            } else best=bridge.choose(p,best);""",
        ),
    ):
        if src.count(before) != 1:
            raise ValueError("Changed comparison pathway")
        src = src.replace(before, after)
    return src


def validate(x, before, reply, ev, arm):
    a, b, left, right, n, prior, normal, slot, yes, no, j, k, out = ev[:13]
    gate, orig, alt, d0, d1, d2, d3 = ev[13:]
    pos = decimals(x)
    if (
        len(x) != n
        or not pos
        or left != pos[0]
        or right != (pos[-1] if len(pos) > 1 else b)
        or not all(0 <= v < n for v in (a, b, j, k))
        or not 0 <= prior < 131072
        or slot not in range(3)
        or yes not in (0, 1)
        or no not in (0, 1)
        or normal != before[0][0]
        or out != reply[0][0]
        or not all(math.isfinite(v) for v in ev[13:])
    ):
        raise ValueError("Invalid comparison replay")
    q = arm in (THRESHOLD, BOTH, HIGH, LOW)
    v = arm in (VALUE, BOTH, HIGH, LOW)
    if (j, k) != (left if q else a, right if v else b):
        raise ValueError("Intervention on an unregistered position")
    d = (d0, d1, d2, d3)[int(q) + 2 * int(v)]
    op = 1 if arm in (PLUS, HIGH) else -1 if arm in (MINUS, LOW) else alt if q else orig
    if slot != 2 or gate < h.s.GATE:
        expected = normal
    elif j + 2 >= n or k + 2 >= n:
        expected = prior
    elif op * d > 0:
        expected = YES if yes else prior
    else:
        expected = NO if no else prior
    if expected != out or (out == normal and reply != before):
        raise ValueError("Decision outside intervention or later reply drift")


engine = isolated(h)
engine.SCRIPT, engine.ROOT, engine.READY = SCRIPT, ROOT, READY
engine.parent, engine.A, engine.HEAD = z, A, z.fit.head(z.C, A)
engine.N, engine.ORDER, engine.POINT = N, ORDER, POINT
engine.cases, engine.validate = cases, validate
backend = isolated(RUNNER.backend)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT, program
engine.native = backend.native(RUNNER.TOOLS)
previous = engine.config


def config():
    from binding_portable import checksum

    return {**previous(), "protocol": checksum(h.SCRIPT)}


engine.config = config
checked = engine.checked


def jobs():
    for job in engine.jobs():
        yield replace(job, key=job.key.replace("catalog-handoff-", "catalog-decision-"))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            engine.native.build()
            engine.native.built()
        else:
            engine.run()
