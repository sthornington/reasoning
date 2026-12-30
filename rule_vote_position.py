"""Cross prefix and final-position effects of the exported rank-four edit."""

import os
import subprocess
import sys

import rule_vote_span as span
import rule_vote_unseen as u
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

gpu, v, f = u.fin.probe, span.v, span.f
EDIT = span.ARMS[3]
ROOT = u.ROOT / "positions"
PIN = "63f7c9ca43935b53238768b5acfe2807073ebd7b8328e153efba7801be5051f1"
IDS = ROOT / "inputs.json"
SRC = ROOT / "cross.cpp"
EXE = ROOT / "cross"
DONE = ROOT / "effects.json"
N = 864
STRIDE = f.VECTOR.size + f.CAPTURE.size
STAGES = ("base", "full", "last", "prefix")


def prepare():
    from transformers import AutoTokenizer

    live = v.p.q.ex.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )

    def encode(examples):
        out = []
        for (system, text), (gold, *_) in examples:
            ids, target = v.lessons.m.nt.transfer.encode(
                tok, {"system": system, "user": text, "gold": gold}
            )
            out.append([ids, target[0]])
        return out

    if encode(u.fin.cases()) != [list(z[2:]) for z in u.cross.inputs()]:
        raise ValueError("Changed prompt template")
    data = encode(u.cases())
    if digest(data) != PIN:
        raise ValueError("Wrong held-out cases")
    ROOT.mkdir(exist_ok=True, parents=True)
    write(IDS, {"ids": data, "questions": u.PIN})
    inputs()
    print("Verified", len(data), "new requests and 432 prior ones")


def inputs():
    doc = read(IDS)
    pairs = doc["ids"]
    if doc["questions"] != u.PIN or digest(pairs) != PIN or len(pairs) != N:
        raise ValueError("Unregistered input")
    for (x, y), (_, gold) in zip(pairs, u.cases(), strict=True):
        if x[-4:] != [34, 35, 6566, 1058] or y != u.cross.r.s.VOTE[gold[0]]:
            raise ValueError("Incorrect first token")
    return pairs


def source():
    text = gpu.source()
    for old, new in [
        (
            "    int count = 0;",
            """    int count=0, donor=-1;
    bool seen=false;
    std::ifstream file;
    std::array<float,dim> last;""",
        ),
        ("argc == 5", "argc == 6"),
        (
            "    Capture state;",
            """    Capture state;
    if(std::strcmp(argv[5],"-")) {
        state.file.open(argv[5],std::ios::binary);
        check(bool(state.file),"No reference file");
    }""",
        ),
        (
            "state.count = 0;",
            """state.count = 0; state.seen=false;
        check(bool(std::cin >> state.donor) && state.donor>=-2 && state.donor<864, "Wrong position");""",
        ),
        (
            '    if (ask) return std::strcmp(t->name, "result_norm") == 0;',
            """
    auto &tap=*static_cast<Capture *>(data);
    bool at=!std::strcmp(t->name,"l_out-23");
    if(ask) return at || !std::strcmp(t->name,"result_norm");
    if(at) {
        check(!tap.seen && ggml_is_contiguous(t) && t->type==GGML_TYPE_F32 && t->ne[0]==dim,"Wrong output site");
        size_t offset=(ggml_nelements(t)-dim)*sizeof(float);
        ggml_backend_tensor_get(t,tap.last.data(),offset,sizeof(tap.last));
        if(tap.donor!=-1) {
            auto replacement=tap.last;
            if(tap.donor>=0) {
                size_t stride=(2*dim+4)*sizeof(float);
                check(tap.file.seekg(stride*tap.donor) &&
                    tap.file.read(reinterpret_cast<char *>(replacement.data()),sizeof(replacement)),"No matched position");
            }
            ggml_backend_tensor_set(t,replacement.data(),offset,sizeof(replacement));
            std::array<float,dim> readback;
            ggml_backend_tensor_get(t,readback.data(),offset,sizeof(readback));
            check(readback==replacement,"Failed to set last position");
        }
        tap.seen=true;
        return true;
    }
    check(tap.seen,"Skipped intervention");""",
        ),
        (
            "raw.write(reinterpret_cast<const char *>(state.values.data())",
            """raw.write(reinterpret_cast<const char *>(state.last.data()),sizeof(state.last));
        raw.write(reinterpret_cast<const char *>(state.values.data())""",
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError("Changed runtime source")
        text = text.replace(old, new)
    return text


def order(stage):
    if stage not in STAGES:
        raise ValueError("Wrong stage")
    if stage in STAGES[:2]:
        return [(j, -1) for j in range(N)]
    return (
        [(j, -2) for j in range(17, N, 36)]
        + [(j, j) for j in range(N)]
        + [(j, -1) for j in range(17, N, 36)]
    )


def prepare_job():
    from campaign import Work

    return Work(
        "vote-position-prepare",
        IDS,
        ("./torch-run", "rule_vote_position.py", "prepare"),
        (u.cross.IDS, u.marker(span.reset)),
    )


def job():
    from campaign import Work

    return Work(
        "vote-position",
        DONE,
        (*u.fin.t.job(span.PARENT, "direct").command[:-3], "rule_vote_position.py"),
        (IDS, u.marker(span.reset), span.DONE),
    )


def path(stage):
    if stage not in STAGES:
        raise ValueError("Unknown stage")
    return ROOT / (stage + ".bin")


def config():
    if SRC.read_text() != source():
        raise ValueError("Changed endpoint")
    return {
        "version": 1,
        "arm": EDIT,
        "width": span.WIDTH,
        "study": read(span.DONE)["digest"],
        "model": gpu.config("parent")["model"],
        "parent": gpu.config("parent")["adapter"],
        "adapter": span.records()["files"][EDIT]["sha256"],
        "direct": [
            read(u.marker(arm))["digest"] for arm in ("parent", EDIT, span.reset)
        ],
        "src": checksum(SRC),
        "probe": checksum(EXE),
        "requests": digest(inputs()),
        "order": digest([order(stage) for stage in STAGES]),
    }


def replay(files):
    scores = {}
    prior = {}
    matches = 0
    for stage in STAGES:
        stream = files[stage].read_bytes()
        plan = order(stage)
        if len(stream) != STRIDE * len(plan):
            raise ValueError("Bad intervention count")
        scores[stage] = []
        if stage in STAGES[:2]:
            prior[stage] = stream
        else:
            ref = prior["base" if stage == "last" else "full"]
        for n, (j, donor) in enumerate(plan):
            raw = stream[n * STRIDE : (n + 1) * STRIDE]
            cap = f.CAPTURE.unpack(raw[f.VECTOR.size :])
            selected = f.winner(cap[-4:])
            if stage not in STAGES[:2]:
                before = ref[j * STRIDE : (j + 1) * STRIDE]
                if raw[: f.VECTOR.size] != before[: f.VECTOR.size]:
                    raise ValueError("Different recipient")
                if donor < 0:
                    if raw != before:
                        raise ValueError("Changed identity or rollback")
                    matches += 1
                    continue
                if donor != j:
                    raise ValueError("Unmatched prompts")
            if len(scores[stage]) != j:
                raise ValueError("Mismatched order")
            scores[stage].append([selected, f.margin(cap[-4:])])
    if matches != 96 or any(len(s) != N for s in scores.values()):
        raise ValueError("Unverified swaps")
    return {
        "scores": scores,
        "controls": matches,
        "traces": {stage: checksum(p) for stage, p in files.items()},
    }


def checked(file=None):
    doc = read(file or DONE)
    if (
        doc["config"] != config()
        or doc["digest"] != digest(doc["data"])
        or doc["data"] != replay({s: path(s) for s in STAGES})
    ):
        raise ValueError("Invalid endpoint intervention")
    return doc["data"]


def run():
    u.checked(span.reset)
    u.checked(EDIT)
    SRC.write_text(source())
    v.runner.BUILD.build(SRC, EXE)
    cfg = config()

    def verify():
        if (
            checksum(v.BASE) != cfg["model"]
            or checksum(v.ADAPTER) != cfg["parent"]
            or checksum(span.path(EDIT)) != cfg["adapter"]
        ):
            raise ValueError("Changed deployment")

    verify()
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    examples = inputs()
    files = {s: path(s).with_suffix(".partial") for s in STAGES}
    for stage in STAGES:
        adapter = v.ADAPTER if stage in ("base", "last") else span.path(EDIT)
        donor = {"last": files["full"], "prefix": files["base"]}.get(stage, "-")
        log = ROOT / (stage + ".log")
        plan = order(stage)
        print("Position", stage, len(plan))
        lines = [str(len(plan))]
        for j, d in plan:
            x = examples[j][0]
            lines.append(" ".join(map(str, [len(x), *x, d])))
        with log.open("wb") as stream:
            subprocess.run(
                [
                    str(EXE),
                    str(v.BASE),
                    str(adapter),
                    str(files[stage]),
                    str(v.THREADS),
                    str(donor),
                ],
                input="\n".join(lines) + "\n",
                text=True,
                stderr=stream,
                env=env,
                check=True,
            )
        if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
            raise ValueError("No offload")
    verify()
    data = replay(files)
    for stage, p in files.items():
        p.replace(path(stage))
    pending = DONE.with_suffix(".pending")
    write(pending, {"config": cfg, "data": data, "digest": digest(data)})
    checked(pending)
    pending.replace(DONE)
    print(*report(), sep="\n")


def report():
    if not DONE.is_file():
        return []
    data = checked()
    scores = data["scores"]
    choices = {stage: [x[0] for x in s] for stage, s in scores.items()}
    labels = [y for _, y in inputs()]
    correct = {
        s: {i for i, (token, y) in enumerate(zip(c, labels, strict=True)) if token == y}
        for s, c in choices.items()
    }
    same = []
    for stage, arm in (("base", "parent"), ("full", EDIT)):
        u.checked(arm)
        replies = read(u.marker(arm))["data"]["replies"]
        same.append(
            sum(
                (text.split()[:1] == ["YES"] and token == v.YES)
                or (text.split()[:1] == ["NO"] and token == v.NO)
                for token, (text, _, _) in zip(choices[stage], replies, strict=True)
            )
        )
    baseline = correct["base"]
    original = u.checked("parent")["Replies"]
    lost = original - u.checked(EDIT)["Replies"]
    gained = u.checked(EDIT)["Replies"] - original
    lines = []
    for s in ("base", "last", "prefix", "full"):
        c = correct[s]
        lines.append(
            row(
                s,
                len(c),
                len(c - baseline),
                len(baseline - c),
                len(gained & c),
                len(lost - c),
                sum(x == y for x, y in zip(choices[s], choices["full"], strict=True)),
            )
        )
    return [
        "### Which positions produce the gains and losses?",
        "",
        f"At the output of layer 23 on 864 independent questions, replace the last position with its counterpart from the other file on the same prompt. Last uses the original prefix and edited last position. Prefix uses the opposite combination. Only the down projection at this site changed between files. All {data['controls']} identity and rollback controls matched. First tokens agreed with full generated verdicts in {same[0]} original and {same[1]} edited answers.",
        "",
        f"Only first tokens are scored here. Of the {len(gained)} complete answers previously gained by the activation-based file, count correct first tokens. Of the {len(lost)} complete answers it lost, count incorrect first tokens. Agreement compares all first tokens to the fully edited file. The two hybrids are diagnostic interventions.",
        "",
        "| Condition | Right | Gained | Lost | Correct on gains | Wrong on losses | Agreement |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    else:
        run()
