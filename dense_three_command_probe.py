"""Isolate command detection, coordinate selection and response to a supplied coordinate."""

import math
import struct
import sys
from functools import cache
from pathlib import Path
from random import Random

import dense_three_alphabet_tools as tools
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
study, fit, runner = tools.trial, tools.fit, tools.runner
ROOT = fit.ROOT / "opening"
t = study.parent.prior.control.t
backend = isolated(runner.base.base)
backend.ROOT, backend.SCRIPT = ROOT, SCRIPT
ORDER = (fit.BASE, fit.ROUTE, fit.RESET)
POINT = struct.Struct("<9i2f")
FACT, WEB = 19267, 1488
DETECT, MINIMUM = struct.unpack("<2f", struct.pack("<2f", 0.7, 0.35))
N = 240 + 192
REPEAT = tuple(range(1, N, 17))


def program(kind):
    if kind != runner.LOGIC:
        raise ValueError("Expected a prompt replay")
    code = runner.program(kind)
    start = code.index("            best=bridge.choose(p,best);")
    end = code.index("        check(bool(raw)", start)
    return (
        code[:start]
        + """
            check(step==0 && bridge.mode==4,"Wrong command mode");
            const int slot=bridge.slot;
            const float detect=bridge.decision[24];
            const int top=std::max_element(bridge.decision.begin(),bridge.decision.begin()+23)-bridge.decision.begin();
            int32_t record[9]={slot,int(detect>=0.7f),best,bridge.choose(p,best)};
            bridge.decision[24]=1;
            record[4]=bridge.choose(p,best);
            record[5]=top;
            bridge.slot=top;
            record[6]=bridge.choose(p,best);
            bridge.slot=0;
            record[7]=bridge.choose(p,best);
            bridge.slot=1;
            record[8]=bridge.choose(p,best);
            bridge.slot=slot;
            bridge.decision[24]=detect;
            check(bridge.choose(p,best)==record[3],"Non-reversible command intervention");
            float scores[2]={detect,bridge.decision[top]};
            raw.write(reinterpret_cast<const char*>(record),sizeof(record));
            raw.write(reinterpret_cast<const char*>(scores),sizeof(scores));
            break;
        }
"""
        + code[end:]
    )


backend.program = program
native = backend.native(runner.LOGIC)


def marker(c, a):
    if c not in fit.cap.CUTS or a not in ORDER:
        raise ValueError("Unexpected session replay")
    return ROOT / c / (a + ".json")


@cache
def examples(c, a):
    p = study.REPLAY
    z = tools.stage(c)
    original = z.checked(a)
    prompts = []
    openings = []
    groups = []
    for name, bench in z.s.PANELS:
        ids, answers, *_ = z.collect(z.batches(a, name, 0), len(bench.panel()))
        if [r[0] for r in answers] != original[4][name][: len(ids)]:
            raise ValueError("Changed opening replies")
        prompts.extend([[0, 0, *v] for v in ids])
        openings.extend(r[0][0] for r in answers)
        groups.extend(q["need"] for q in bench.panel())
    independent = study.stage(c, p).checked(p, a)[0]
    seq = study.inputs(p)
    for i in sorted(Random(90147).sample(range(len(seq)), 192)):
        prompts.append(seq[i])
        openings.append(independent[i][0][0])
        groups.append("logic")
    if (
        len(prompts) != N
        or len(set(map(tuple, prompts))) != N
        or any(r[:2] != [0, 0] for r in prompts)
    ):
        raise ValueError("Duplicate or externally controlled request")
    return prompts, openings, groups


def config(c, a):
    return {
        "source": checksum(SCRIPT),
        "runner": native.built(),
        "student": fit.checked(c)["files"][fit.BASE if a == fit.RESET else a],
        "head": checksum(fit.head(c, a)),
        "tools": read(tools.stage(c).marker(a))["digest"],
        "transfer": read(study.stage(c, study.REPLAY).marker(study.REPLAY, a))[
            "digest"
        ],
        "requests": digest(examples(c, a)),
        "arm": a,
        "cut": c,
    }


def validate(r, observed):
    slot, gate, best, natural, opened, top, ranked, facts, web, detect, score = r
    if (
        not all(math.isfinite(v) for v in (detect, score))
        or not 0 <= top < 23
        or gate != int(detect >= DETECT)
        or slot != (top if score >= MINIMUM else -1)
        or any(not 0 <= v < 131072 for v in r[2:9])
        or natural != observed
        or facts not in (FACT, best)
        or web not in (WEB, best)
        or natural != (opened if gate else best)
        or opened != (ranked if slot >= 0 else best)
        or (top < 2 and ranked != (facts, web)[top])
    ):
        raise ValueError("Inconsistent command intervention")


def parse(raw, expected, repeats):
    n = len(expected)
    end = POINT.size * (n + len(repeats))
    sec, kib = t.b.STATS.unpack(raw[end:])
    rows = list(POINT.iter_unpack(raw[:end]))
    if (
        not 0 < sec < 7200
        or not 1 < kib < 128 * 2**20
        or rows[n:] != [rows[i] for i in repeats]
    ):
        raise ValueError("Unstable counterfactuals")
    for r, token in zip(rows[:n], expected, strict=True):
        validate(r, token)
    return rows[:n]


def checked(c, a, file=None):
    p = marker(c, a)
    doc = t.j.c.load(file or p, config(c, a))
    raw = p.with_suffix(".bin")
    if doc["sha"] != checksum(raw) or not 0 < doc["seconds"] < 7200:
        raise ValueError("Probe changed")
    rows = parse(raw.read_bytes(), examples(c, a)[1], REPEAT)
    if a == fit.RESET and rows != checked(c, fit.BASE):
        raise ValueError("Command probes changed on reload")
    if a == fit.ROUTE:
        old = checked(c, fit.BASE)
        for r, q in zip(rows, old, strict=True):
            if r[:2] + r[5:6] + r[9:] != q[:2] + q[5:6] + q[9:]:
                raise ValueError("Final residual changed an earlier gate")
    return rows


def run(c):
    from memory_watch import prepare_student

    (ROOT / c).mkdir(exist_ok=True, parents=True)
    with study.physical.engine().active(c):
        for a in ORDER:
            path = marker(c, a)
            if not path.exists():
                cfg = config(c, a)
                seq = examples(c, a)[0]
                n, ref, files, _ = study.physical.engine().deployment(c)
                vector = fit.head(c, a)
                verify = t.t.c.tr.r.t.a.verify
                verify(ref, files)
                prepare_student([SCRIPT.name])
                tmp, sec = t.t.execute(
                    n, files, seq + [seq[i] for i in REPEAT], native.EXE, path, vector
                )
                verify(ref, files)
                tmp.replace(path.with_suffix(".bin"))
                Path(str(tmp) + ".trace").replace(path.with_suffix(".trace"))
                t.j.c.save(
                    path,
                    cfg,
                    {"sha": checksum(path.with_suffix(".bin")), "seconds": sec},
                    lambda file, arm=a: checked(c, arm, file),
                )
            result = checked(c, a)
            print("Verified command comparison", c, a, len(result), flush=True)


def build_job():
    from campaign import Work

    return Work(
        "command-probe-build",
        native.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (runner.native(runner.LOGIC).BUILD,),
    )


def job(c):
    from campaign import Work

    return Work(
        "command-probe-" + c,
        marker(c, fit.RESET),
        (*fit.cap.twin.job(fit.cap.twin.CUTS[0]).command[:-2], SCRIPT.name, c),
        (native.BUILD, tools.marker(c), study.marker(c, study.REPLAY)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
            print("Command probe built")
        else:
            run(sys.argv[1])
