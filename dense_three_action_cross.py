"""Change only the detector or action at the first step of a verified tool history."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_translate_tools as prior
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit, t = prior.fit, prior.t
gate = fit.trace.gate
ROOT = fit.ROOT / "action"
BUILD, EXE, READY = ROOT / "native.json", ROOT / "opening", ROOT / "cross.json"
N = 240
BASE, ON, CHOICE, BOTH, WRONG, RESET = ORDER = (
    "normal",
    "enable",
    "action",
    "both",
    "swap",
    "restore",
)
POINT = struct.Struct("<8i2f")
THRESHOLD, ACTIVE = struct.unpack("<2f", struct.pack("<2f", 0.35, 0.7))


def program():
    code = prior.x.program(t.MAIN)

    def patch(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError("Unknown inference site")
        code = code.replace(old, new)

    patch("rows<=1440", "rows<=1500")
    patch(
        "    Bridge bridge;",
        '    std::ofstream trace(std::string(argv[3])+".opening", std::ios::binary);\n    Bridge bridge;',
    )
    patch("        int n;", "        int n,arm,target;")
    patch(
        "bool(std::cin >> n) && n > 4",
        "bool(std::cin >> n >> arm >> target) && (n-=2)>4 && arm>=0 && arm<=5 && target>=0 && target<=2",
    )
    patch(
        "            best=bridge.choose(p,best);",
        """
            if(step==0) {
                check(bridge.mode==4,"Unexpected command readout");
                const int slot=bridge.slot, plain=best;
                const auto saved=bridge.decision;
                const int natural=bridge.choose(p,plain);
                const auto it=std::max_element(saved.begin(),saved.begin()+23);
                int32_t data[8]={slot,int(it-saved.begin()),plain,natural,0,0,0,0};
                float scores[2]={saved[24],*it};
                bridge.decision[24]=1;
                data[7]=bridge.choose(p,plain);
                for(int k=0;k<3;++k) {
                    bridge.slot=k;
                    data[4+k]=bridge.choose(p,plain);
                }
                trace.write(reinterpret_cast<const char*>(data),sizeof(data));
                trace.write(reinterpret_cast<const char*>(scores),sizeof(scores));
                check(bool(trace),"Trace unavailable");
                bridge.decision=saved;
                bridge.slot=slot;
                if(arm==1 || arm==3 || arm==4) bridge.decision[24]=1;
                if(arm==2 || arm==3) bridge.slot=target;
                if(arm==4) bridge.slot=target==1 ? 0 : 1;
                best=bridge.choose(p,plain);
                bridge.decision=saved;
                bridge.slot=slot;
                check(bridge.choose(p,plain)==natural,"Failed to restore first choice");
            } else best=bridge.choose(p,best);""",
    )
    return code


@cache
def runner():
    z = isolated(gate)
    z.ROOT, z.SCRIPT, z.BUILD, z.EXE, z.program = ROOT, SCRIPT, BUILD, EXE, program
    check = z.built
    z.built = lambda file=BUILD: check(file)
    return z


def target(q):
    steps = prior.stage().s.g.e.NEEDS[q["need"]]
    return 2 if not steps else ("facts", "web").index(steps[0])


@cache
def cases():
    engine = prior.stage()
    engine.checked(fit.RESET)
    engine.checked(fit.BOTH)
    result = []
    for label, bench in engine.s.PANELS:
        qs = bench.panel()
        ids, replies, *_ = engine.collect(engine.batches(fit.BOTH, label, 0), len(qs))
        result.extend(
            (label, q, seq, item) for q, seq, item in zip(qs, ids, replies, strict=True)
        )
    if (
        len(result) != N
        or len({tuple(r[2]) for r in result}) != N
        or sum(target(q) == 2 for _, q, _, _ in result) != 48
    ):
        raise ValueError("Missing first-turn requests")
    return result


def inputs():
    return [
        [arm, target(q), *seq] for arm in range(len(ORDER)) for _, q, seq, _ in cases()
    ]


def config():
    return {
        "native": runner().built(),
        "prompts": digest(inputs()),
        "driver": checksum(SCRIPT),
        "prior": read(prior.stage().marker(fit.BOTH))["digest"],
        "head": fit.checked()["files"][fit.BOTH],
        "model": prior.trial.deployment()[1],
    }


def check_point(point, action, reply, base):
    slot, top, plain, natural, facts, web, answer, forced, enable, strength = point
    if (
        not all(map(math.isfinite, (enable, strength)))
        or not 0 <= top < 23
        or slot != (top if strength >= THRESHOLD else -1)
        or (facts, web) != (19267, 1488)
        or natural != base[0]
        or not 0 <= plain < 131072
        or not 0 <= answer < 131072
        or action not in (0, 1, 2)
    ):
        raise ValueError("Inconsistent opening")
    if (slot < 0 or enable < ACTIVE) and natural != plain:
        raise ValueError("Closed detector changed the chosen token")
    expected = point[4 + action]
    if (
        reply[1] != forced
        or reply[0] != natural
        or reply[5] != natural
        or reply[3] != expected
        or reply[2] != (expected if enable >= ACTIVE else plain)
        or reply[4] != (facts if action == 1 else web)
        or ((enable >= ACTIVE or slot < 0) and reply[1] != natural)
    ):
        raise ValueError("Opening intervention changed")


@cache
def checked(file=READY):
    doc = t.j.c.load(file, config())
    raw, trace = [READY.with_suffix(s) for s in (".bin", ".opening")]
    if [checksum(raw), checksum(trace)] != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed first-turn responses")
    n = N * len(ORDER)
    replies, sec, rss = t.b.parse(raw.read_bytes(), n)
    points = list(POINT.iter_unpack(trace.read_bytes()))
    repeat = t.b.d.source.repeats(n)
    if (
        len(points) != n + len(repeat)
        or points[n:] != [points[i] for i in repeat]
        or points[:n] != points[:N] * len(ORDER)
    ):
        raise ValueError("Different original states")
    blocks = {arm: replies[i * N : (i + 1) * N] for i, arm in enumerate(ORDER)}
    for i, (_, q, _, item) in enumerate(cases()):
        check_point(points[i], target(q), [blocks[a][i][0][0] for a in ORDER], item[0])
        if blocks[BASE][i] != item or blocks[RESET][i] != item:
            raise ValueError("Changed independent reply")
        by_token = {}
        for arm in ORDER:
            v = blocks[arm][i]
            if by_token.setdefault(v[0][0], v) != v:
                raise ValueError("Different continuation with unchanged first token")
    return points[:N], blocks, sec, rss


def run():
    if READY.exists():
        return checked()
    cfg = config()
    n, ref, files, _ = prior.trial.deployment()
    head = fit.path(fit.BOTH)
    seq = inputs()

    def verify():
        t.t.c.tr.r.t.a.verify(ref, files)
        if checksum(head) != cfg["head"]:
            raise ValueError("Changed command weights")

    verify()
    tmp, elapsed = t.t.execute(
        n,
        files,
        seq + [seq[i] for i in t.b.d.source.repeats(len(seq))],
        EXE,
        READY,
        head,
    )
    verify()
    path = tmp.replace(READY.with_suffix(".bin"))
    trace = Path(str(tmp) + ".opening").replace(READY.with_suffix(".opening"))
    t.j.c.save(
        READY,
        cfg,
        {"sha": [checksum(path), checksum(trace)], "seconds": elapsed},
        checked,
    )
    print("Verified first replies, counterfactuals and restoration", N, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "tool-action-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (prior.x.BUILD,),
    )
    yield Work(
        "tool-action-cross",
        READY,
        (*t.j.c.d.job().command[:-2], SCRIPT.name),
        (BUILD, prior.stage().marker(fit.RESET)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            runner().build()
            runner().built()
        else:
            run()
