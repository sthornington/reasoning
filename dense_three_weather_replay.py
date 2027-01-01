"""Locate the first failed step in date requests on two topics, without refitting."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_action_fields as fields
import dense_three_request_trial as trial
from binding_portable import checksum
from dense_action_parent import isolated
from dense_three_topic import d
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = trial.ROOT / "weather"
BUILD, EXE, READY = ROOT / "build.json", ROOT / "replay", ROOT / "run.json"
TRACE = READY.with_suffix(".choices")
CHOICE = struct.Struct("<25f")
FREE, WEB, SECOND, ADDRESS, STEPS, BOTH, MASK, RESET = ORDER = (
    "free",
    "source",
    "second",
    "address",
    "steps",
    "both",
    "mask",
    "restore",
)
fit, t, N = trial.fit, fields.t, 288


def program():
    code = fields.program()
    start = code.index("            const auto original=bridge.decision;")
    end = code.index("            reply.push_back(best);", start)
    code = (
        code[:start]
        + """
            const auto original=bridge.decision;
            const int saved=bridge.slot;
            if(step==1) second=original;
            if(arm!=0 && arm!=7) {
                if(step==0) {
                    bridge.decision[24]=1;
                    bridge.slot=1;
                    if(arm==3 || arm==5) {
                        bridge.chosen=2;
                        bridge.start=pos;
                    }
                } else if((arm==2 && step==1) || arm==4 || arm==5) {
                    bridge.decision[24]=1;
                    bridge.slot=step>9 ? 22 : 4+step;
                } else if(arm==6 && saved==1) {
                    auto alt=original;
                    alt[1]=-1e30f;
                    int j=std::max_element(alt.begin(),alt.begin()+23)-alt.begin();
                    bridge.slot=alt[j]>=0.35f ? j : -1;
                }
            }
            best=bridge.choose(p,best);
            bridge.decision=original;
            bridge.slot=saved;
"""
        + code[end:]
    )
    for before, after in [
        ("rows<=1440", "rows<=2500"),
        ("arm<=6", "arm<=7 && target==1"),
        (
            "    std::ofstream raw(",
            """    std::ofstream choices(std::string(argv[3])+".choices",std::ios::binary|std::ios::trunc);
    std::ofstream raw(""",
        ),
        (
            "        std::vector<llama_token> reply;",
            """        std::array<float,25> second{};
        std::vector<llama_token> reply;""",
        ),
        (
            "        int count = int(reply.size());",
            """        choices.write(reinterpret_cast<const char*>(second.data()),sizeof(second));
        int count = int(reply.size());""",
        ),
        (
            "    raw.close();",
            """    choices.close();
    check(bool(choices),"Choice trace failed");
    raw.close();""",
        ),
    ]:
        if code.count(before) != 1:
            raise ValueError("Writer changed")
        code = code.replace(before, after)
    return code


@cache
def runner():
    z = isolated(fields.cross.gate)
    z.ROOT, z.SCRIPT, z.BUILD, z.EXE, z.program = ROOT, SCRIPT, BUILD, EXE, program
    check = z.built
    z.built = lambda file=BUILD: check(file)
    return z


@cache
def cases():
    doc = d.checked()
    qs = list(d.examples(doc["names"]))[d.N :]
    seqs = trial.stage().inputs(trial.DIRECT)[:960]
    cases = []
    for i, (q, (seq, y), actual) in enumerate(
        zip(qs, doc["data"][d.N :], seqs, strict=True)
    ):
        if seq != actual:
            raise ValueError("Different history")
        if not q["gold"].startswith("WEB"):
            continue
        pos = fields.span(seq, y[3:-1])
        if fields.command(1, seq, pos, 7) != y:
            raise ValueError("Unexpected date format")
        cases.append((i, pos, seq, tuple(y)))
    if len(cases) != N or sum(i < 480 for i, *_ in cases) != N // 2:
        raise ValueError("Unexpected topic balance")
    return cases


def inputs():
    return [[a, 1, p, 7, *seq] for a in range(len(ORDER)) for _, p, seq, _ in cases()]


def config():
    return {
        "driver": checksum(SCRIPT),
        "build": runner().built(),
        "input": digest(inputs()),
        "histories": read(d.READY)["digest"],
        "reference": read(trial.marker(trial.DIRECT, fit.MONTH))["digest"],
        "head": fit.checked()["files"][fit.MONTH],
        "model": fields.cross.prior.trial.deployment()[1],
    }


def validate(records, choices, original, examples):
    n = len(examples)
    if len(records) != len(choices) or len(records) != n * len(ORDER):
        raise ValueError("Missing diagnostic")
    blocks = {a: records[j * n : (j + 1) * n] for j, a in enumerate(ORDER)}
    traces = {a: choices[j * n : (j + 1) * n] for j, a in enumerate(ORDER)}
    for k, (i, _, _, gold) in enumerate(examples):
        for arm in ORDER:
            reply = blocks[arm][k]
            tok = reply[0]
            trace = traces[arm][k]
            if len(trace) != 25 or not all(map(math.isfinite, trace)):
                raise ValueError("Invalid decision trace")
            if arm in (FREE, RESET):
                if reply != original[i] or trace != traces[FREE][k]:
                    raise ValueError("Failed restoration")
            elif tok[:1] != gold[:1]:
                raise ValueError("Missed supplied source")
            if tok[0] == gold[0] and (len(tok) < 2 or trace != traces[WEB][k]):
                raise ValueError("Identical prefix gave different decisions")
            if arm == WEB and original[i][0][0] == gold[0] and reply != original[i]:
                raise ValueError("Changed suffix after identical source")
            if arm == SECOND and tok[:2] != gold[:2]:
                raise ValueError("Missed supplied second token")
            if arm == BOTH and tok != gold:
                raise ValueError("Failed positive control")
    return blocks, traces[WEB]


@cache
def checked(file=READY):
    doc = t.j.c.load(file, config())
    raw = READY.with_suffix(".bin")
    if (
        checksum(raw) != doc["sha"]
        or checksum(TRACE) != doc["trace"]
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Changed weather replay")
    n = N * len(ORDER)
    records, _, _ = t.b.parse(raw.read_bytes(), n)
    choices = list(CHOICE.iter_unpack(TRACE.read_bytes()))
    if choices[n:] != [choices[i] for i in t.b.d.source.repeats(n)]:
        raise ValueError("Independent decisions changed")
    return validate(records, choices[:n], trial.stage().checked(fit.MONTH)[0], cases())


def run():
    if READY.exists():
        return checked()
    cfg = config()
    n, ref, files, _ = fields.cross.prior.trial.deployment()
    head = fit.path(fit.MONTH)
    seq = inputs()

    def verify():
        t.t.c.tr.r.t.a.verify(ref, files)
        if checksum(head) != cfg["head"]:
            raise ValueError("Readout changed")

    verify()
    tmp, sec = t.t.execute(
        n,
        files,
        seq + [seq[i] for i in t.b.d.source.repeats(len(seq))],
        EXE,
        READY,
        head,
    )
    verify()
    Path(str(tmp) + ".choices").replace(TRACE)
    raw = tmp.replace(READY.with_suffix(".bin"))
    t.j.c.save(
        READY,
        cfg,
        {"seconds": sec, "sha": checksum(raw), "trace": checksum(TRACE)},
        checked,
    )
    print("Verified original and supplied date sequences", N, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "date-topic-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (fields.BUILD,),
    )
    yield Work(
        "date-topic-replay",
        READY,
        (*t.j.c.d.job().command[:-2], SCRIPT.name, "run"),
        (BUILD, trial.marker(trial.DIRECT, fit.MONTH), d.READY, fit.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            runner().build()
            runner().built()
        elif sys.argv[1:] == ["run"]:
            run()
        else:
            raise ValueError("Unknown date test")
