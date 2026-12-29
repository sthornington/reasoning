"""One-process, one-model temporal intervention on the final feed-forward rows."""

import math
import subprocess
from pathlib import Path

import rule_end as e
import rule_quartet as q
from binding_portable import checksum
from compact_lora_trial import budgets
from inquiry import write
from skills_probe import digest
from width_study import read

m = e.m
ROOT = m.r.ROOT / "timed"
DONE = ROOT / "complete.json"
INPUTS = ROOT / "controls.json"
TOKENS = "e1321ea2d09b9ff776e73cbc8f2f43954bfa9477bae4c10ad1f045a9e287b485"
CPP = Path("timed_rows.cpp")
LIB = Path(".local/llama.cpp").resolve()
BIN = LIB / "build/bin"
EXE = ROOT / "timed_rows"
PANELS = {**m.PANELS, "Fourth": q}
MODES = {"00": "Original", "11": "Double", "10": "First only", "01": "Later only"}


def prepare():
    from campaign import Work

    return Work(
        "rule-timed-inputs",
        INPUTS,
        ("./torch-run", "rule_timed.py", "inputs"),
        (m.DONE,),
    )


def job():
    from campaign import Work

    return Work(
        "rule-timed",
        DONE,
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "rule_timed.py",
        ),
        (m.DONE, e.DONE, INPUTS, *(b.INPUTS for b in PANELS.values())),
    )


def lessons():
    import capacity_lessons as c

    examples = c.examples()
    if digest(examples) != c.LESSONS:
        raise ValueError("Changed command examples")
    return examples[1]


def inputs():
    prompts = [(v["system"], v["user"]) for v in lessons()]
    ids = q.s.tokenize(prompts)["direct"]
    if digest(ids) != TOKENS:
        raise ValueError("Changed check prompts")
    write(INPUTS, ids)


def config():
    cfg, ids = m.config()
    examples = {}
    for label, b in PANELS.items():
        book = b.verified(read(b.INPUTS))[24]
        examples[label] = [
            (book[m.r.live.DIRECT, case.prompt], case.answer) for case in b.questions()
        ]
    full = m.r.cached("eval", "direct")
    qs = m.r.validate_cases()["eval"]
    for domain in ("logic", "riddle"):
        examples[domain] = [
            (full[m.r.live.DIRECT, case.prompt], case.answer)
            for case in qs
            if case.domain == domain
        ]
    control = read(INPUTS)
    if digest(control) != TOKENS:
        raise ValueError("Wrong control panel")
    for label, i, n in (("Verdict", 0, 12), ("Requests", 12, 24), ("Other", 36, 24)):
        examples[label] = [
            (seq, v["gold"])
            for seq, v in zip(control[i : i + n], lessons()[i : i + n], strict=True)
        ]
    if list(map(len, examples.values())) != [144] * 4 + [48, 48, 12, 24, 24] or any(
        not seq or len(seq) + 24 > 384 or seq[-1] != 1058
        for group in examples.values()
        for seq, _ in group
    ):
        raise ValueError("Unexpected timing layout")
    return {
        "model": cfg["signed_source"],
        "bytes": cfg["bytes"],
        "parameters": cfg["parameters"],
        "rows": ids,
        "mode": list(MODES),
        "prompts": digest(examples),
        "batch": 12,
        "budget": 24,
        "source": checksum(CPP),
        "libs": [
            checksum(BIN / v)
            for v in ("libllama.so", "libggml.so", "libggml-base.so", "libggml-cuda.so")
        ],
    }, examples


def build(source=CPP, executable=EXE):
    executable.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            *[f"-I{LIB / x}" for x in ("include", "src", "ggml/include")],
            f"-L{BIN}",
            f"-Wl,-rpath,{BIN}",
            str(source),
            "-lllama",
            "-lggml",
            "-lggml-base",
            "-o",
            str(executable),
        ],
        check=True,
    )


def parse(text, groups):
    lines = iter(text.splitlines())
    by_mode = {}
    first = {}
    for mode in (*MODES, "00"):
        header = next(lines).split()
        if header[:2] != ["MODE", str(int(mode, 2))] or len(header) != 5:
            raise ValueError("Unexpected execution order")
        scores, starts = {}, []
        count = 0
        for label, items in groups.items():
            flags = []
            for _, correct in items:
                length, token, done, raw = next(lines).split()
                if (
                    done not in ("0", "1")
                    or not 1 <= int(length) <= 24
                    or (done == "0" and (int(length) != 24 or raw != "-"))
                ):
                    raise ValueError("Wrong output length")
                answer = (
                    "" if raw == "-" else bytes.fromhex(raw).decode(errors="replace")
                )
                starts.append(int(token))
                count += int(length)
                if label in ("Verdict", "Requests", "Other"):
                    flags.append(
                        "correct"
                        if done == "1" and answer.strip() == correct
                        else "wrong"
                        if done == "1"
                        else "timeout"
                    )
                else:
                    flags.append(e.classify(answer, done == "1", correct))
            scores[label] = flags
        if mode in by_mode:
            if scores != by_mode[mode]["scores"] or starts != first[mode]:
                raise ValueError("Rollback disagreement")
            continue
        first[mode] = starts
        by_mode[mode] = {
            "scores": scores,
            "seconds": float(header[2]),
            "switch": float(header[3]),
            "state": int(header[4]),
            "tokens": count,
        }
    if (
        first["11"] != first["10"]
        or first["00"] != first["01"]
        or next(lines, None) is not None
    ):
        raise ValueError("First tokens changed with continuation policy")
    return by_mode


def validate(data, groups):
    if (
        set(data["modes"]) != set(MODES)
        or set(data["buffers"]) != {"KV", "compute", "model"}
        or not all(0 < v < math.inf for v in data["buffers"].values())
    ):
        raise ValueError("Incomplete runtime")
    total = sum(map(len, groups.values()))
    for doc in data["modes"].values():
        if (
            not 0 <= doc["switch"] <= doc["seconds"] < math.inf
            or not doc["seconds"]
            or not total <= doc["tokens"] <= 24 * total
            or not 82944 <= doc["state"] <= 84000
            or set(doc["scores"]) != set(groups)
            or any(
                len(v) != len(groups[k]) or set(v) - set(e.KINDS)
                for k, v in doc["scores"].items()
            )
        ):
            raise ValueError("Bad timing results")


def checked():
    cfg, groups = config()
    doc = read(DONE)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed timing results")
    validate(doc["data"], groups)
    return doc["data"]


def run():
    cfg, groups = config()
    path = m.t.path(m.BASE)
    if checksum(path) != cfg["model"]:
        raise ValueError("Wrong signed model")
    build()
    seqs = [v for examples in groups.values() for v, _ in examples]
    text = " ".join(map(str, cfg["rows"])) + "\n" + str(len(seqs)) + "\n"
    text += "".join(str(len(v)) + " " + " ".join(map(str, v)) + "\n" for v in seqs)
    log = ROOT / "inference.log"
    with log.open("wb") as fp:
        proc = subprocess.run(
            [str(EXE), str(path)],
            input=text.encode(),
            stdout=subprocess.PIPE,
            stderr=fp,
            check=True,
        )
    modes = parse(proc.stdout.decode("ascii"), groups)
    data = {
        "modes": modes,
        "buffers": budgets(log.read_text(errors="replace"), m.BASE, adapter=False),
    }
    validate(data, groups)
    if checksum(path) != cfg["model"] or config()[0] != cfg:
        raise ValueError("Runtime inputs changed")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print(
        "One file, rollback checked",
        [(k, len(e.pairs(v["scores"]["Fourth"]))) for k, v in modes.items()],
        flush=True,
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["inputs"]:
        inputs()
    elif len(sys.argv) == 1:
        run()
    else:
        raise ValueError("Unexpected action")
