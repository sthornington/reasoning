"""Forced first disagreement followed by normal, independent decoding."""

import math
import subprocess
import sys
from pathlib import Path
from time import monotonic

import dense_partial_trial as old
from binding_portable import checksum
from width_study import read

z, t, p = old.z, old.t, old.p
ARMS = (z.START, z.SELF)
STAGES = ("same", "work", "stop", "answer")
ACTIONS = ("original", "exchange", "third")
ROOT = t.ROOT / "forks"
CPP = Path(__file__).with_suffix(".cpp")
READY, EXE, DONE = (ROOT / name for name in ("ready.json", "choices", "results.json"))


def runtime():
    return {
        "driver": checksum(Path(__file__)),
        "source": checksum(CPP),
        "base": p.runtime(),
    }


def built(file=READY):
    doc = t.c.load(file, runtime())
    if doc != {"binary": checksum(EXE)}:
        raise ValueError("Different binary")
    return doc


def build():
    if READY.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    p.p.BUILD.build(CPP, EXE)
    if (
        subprocess.check_output([str(EXE)], env=p.env(), text=True)
        != "Controller verified\n"
    ):
        raise ValueError("Invalid controller")
    t.c.save(READY, runtime(), {"binary": checksum(EXE)}, built)


def cases(study):
    _, rows, _ = study
    ref = []
    files = []
    for arm in ARMS:
        _, _, records = old.checked(arm, study)
        first, second = p.ORDERS
        if any(records[second]["divergence"]):
            raise ValueError("Original student not stable")
        calls = [pair for _, batch in records[first]["calls"] for pair in batch]
        ref.append(
            [
                [r["pred"], n, r["done"], state]
                for r, (n, state) in zip(records[first]["rows"], calls, strict=True)
            ]
        )
        model, adapter = old.setup(arm, study)[-1]
        if files and model != files[0]:
            raise ValueError("Different base model")
        if not files:
            files.append(model)
        files.append(adapter)
    if len(set(files)) != 3 or len(rows) != 224:
        raise ValueError("Unexpected panel")
    return (
        files,
        [r[0] for r in rows[t.N :]],
        [list(x) for x in zip(*ref, strict=True)][t.N :],
    )


def config(panel):
    return {
        "runner": built(),
        "runtime": runtime(),
        "panel": panel[2]["digest"],
        "originals": [read(old.marker(arm))["digest"] for arm in ARMS],
        "teacher": read(t.TEACHER)["digest"],
        "inputs": read(t.INPUTS)["digest"],
        "adapter_trial": checksum(Path(old.__file__)),
    }


def parse(stream):
    tag, fork, stage, *gaps = stream.readline().split()
    if tag != "FORK" or len(gaps) != 4:
        raise ValueError("Missing decision")
    choices = []
    for _ in ARMS:
        replies = []
        for _ in ACTIONS:
            result, diff = p.prediction(stream.readline())
            if diff != -1:
                raise ValueError("Unexpected comparison")
            replies.append([result.text, result.tokens, result.done, result.state])
        choices.append(replies)
    return [int(fork), int(stage), list(map(float, gaps)), choices]


def validate(sample, reference):
    fork, stage, gaps, choices = sample
    if (
        type(fork) != int
        or type(stage) != int
        or not -1 <= fork < 768
        or not 0 <= stage < len(STAGES)
        or (stage == 0) != (fork == -1)
        or len(gaps) != 4
        or any(not 0 <= g < math.inf for g in gaps)
        or len(choices) != 2
        or len(reference) != 2
    ):
        raise ValueError("Invalid branch")
    for ref, results in zip(reference, choices, strict=True):
        if len(results) != 3 or results[0] != ref:
            raise ValueError("Original responses differed")
        for answer, n, done, state in results:
            if (
                not isinstance(answer, str)
                or type(n) != int
                or type(done) != bool
                or (not done and answer)
                or not max(0, fork) < n <= 768
                or state not in ("early", "closed", "limit")
                or state == "limit"
                and n <= 744
            ):
                raise ValueError("Incorrect final record")
    if fork == -1 and (
        any(gaps) or any(v != reference[0] for row in choices for v in row)
    ):
        raise ValueError("Changed unchanged case")


def check(data, reference, complete):
    if (
        len(reference) != 128
        or len(data) > 128
        or complete
        and len(data) != 128
        or len(data) < 128
        and len(data) % 12
    ):
        raise ValueError("Inconsistent coverage")
    for j, sample in enumerate(data):
        validate(sample, reference[j])
    return data


def checked(file=DONE):
    panel = t.study()
    _, _, reference = cases(panel)
    return check(t.c.load(file, config(panel)), reference, True)


def run():
    if DONE.exists():
        return checked()
    panel = t.study()
    t.teacher(panel)
    cfg = config(panel)
    files, ids, reference = cases(panel)
    tmp = DONE.with_suffix(".progress")
    data = check(t.c.load(tmp, cfg) if tmp.exists() else [], reference, False)
    log = DONE.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(EXE), *map(str, files)],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            if proc.stdout.readline().strip() != "READY":
                raise ValueError("Launch failed")
            for start in range(len(data), len(ids), 12):
                part = ids[start : start + 12]
                begin = monotonic()
                proc.stdin.write(
                    str(len(part))
                    + "\n"
                    + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in part)
                )
                proc.stdin.flush()
                data.extend(parse(proc.stdout) for _ in part)
                t.c.save(
                    tmp, cfg, data, lambda f: check(t.c.load(f, cfg), reference, False)
                )
                print(
                    "Verified exchanges",
                    len(data),
                    "batch seconds",
                    round(monotonic() - begin, 2),
                    flush=True,
                )
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Incomplete comparison")
        finally:
            if proc.poll() is None:
                proc.terminate()
    if "offloaded 27/27 layers to GPU" not in log.read_text(errors="replace"):
        raise ValueError("Wrong placement")
    if cfg != config(panel):
        raise ValueError("Changed trial")
    checked(tmp)
    tmp.replace(DONE)


def jobs():
    from campaign import Work

    cmd = (*t.c.d.job().command[:-2], "dense_fork.py")
    yield Work("first-fork-build", READY, (*cmd, "build"), (p.READY,))
    yield Work(
        "first-fork",
        DONE,
        (*cmd, "run"),
        (READY, t.TEACHER, *(old.marker(arm) for arm in ARMS)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"build": build, "run": run}[sys.argv[1]]()
