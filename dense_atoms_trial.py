"""Run all three puzzle decisions using a reloaded, constrained student."""

import math
import sys
from functools import lru_cache
from pathlib import Path

import dense_atoms_fit as f
import dense_holdout as h
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

a = f.a
BASE = "baseline"
RESET = "reopen"
ORDER = (BASE, f.OUTCOME, f.OFFSET, f.SHUFFLE, f.BITS, RESET)
STAGES = ("judge", "count", "choose")


def marker(k):
    if k not in ORDER:
        raise ValueError(k)
    return a.ROOT / (k + ".json")


@lru_cache(maxsize=1)
def inputs():
    texts = [q.prompt for q in a.t.rows(a.t.BASE)]
    texts.extend(q.prompt for q in h.dataset()[0][0] if q.domain == "logic")
    cases = [a.parse(x) for x in texts]
    atoms = {p for t in cases for p in a.prompts(t)}
    if len(cases) != 248 or len(atoms) != 969 or atoms.intersection(a.train()[1]):
        raise ValueError("Unexpected overlap or size")
    return cases


def count_prompt(bits):
    labels = ", ".join(a.LABELS[i] for i in bits)
    return f"Answers in order: {labels}. How many of these four answers are YES? Give only one number written as a word: zero, one, two, three or four."


def choice_prompt(numbers, need):
    options = ", ".join(
        f"{letter} = {a.LABELS[i + 2]}"
        for letter, i in zip("ABCD", numbers, strict=True)
    )
    return f"Four options: {options}. Which option has the value {a.LABELS[2 + need]}? Give only the letter."


def act(cases, engine, bias):
    def step(stage, prompts, start, stop):
        unique = list(dict.fromkeys(prompts))
        packet = engine(stage, unique)
        rows = packet["rows"]
        if (
            packet["prompts"] != digest(unique)
            or len(rows) != len(unique)
            or not (0 < packet["seconds"] < math.inf)
        ):
            raise ValueError("Changed prompt batch")
        mapping = {}
        for p, (n, top, scores) in zip(unique, rows, strict=True):
            if (
                not 6 < n <= 512
                or not 0 <= top < 131072
                or len(scores) != len(a.IDS)
                or not all(map(math.isfinite, scores))
            ):
                raise ValueError("Bad token record")
            mapping[p] = (
                max(
                    range(start, stop),
                    key=lambda j: scores[j] + (bias if j == 0 else 0),
                )
                - start
            )
        return [mapping[p] for p in prompts]

    bits = step("judge", [p for case in cases for p in a.prompts(case)], 0, 2)
    counts = step(
        "count", [count_prompt(bits[i : i + 4]) for i in range(0, len(bits), 4)], 2, 7
    )
    choices = step(
        "choose",
        [choice_prompt(counts[4 * i : 4 * i + 4], t[1]) for i, t in enumerate(cases)],
        7,
        11,
    )
    return [
        (bits[16 * i : 16 * i + 16], counts[4 * i : 4 * i + 4], t[0][choice])
        for i, (t, choice) in enumerate(zip(cases, choices, strict=True))
    ]


def config(k):
    marker(k)
    data = f.records()
    return {
        "version": 1,
        "key": k,
        "source": checksum(Path(__file__)),
        "probe": checksum(Path("dense_atoms.py")),
        "fit": read(f.DONE)["digest"],
        "cases": digest(inputs()),
        "adapter": data["files"][k]["sha256"] if k in f.ARMS else None,
        "bias": data["bias"] if k == f.OFFSET else 0.0,
    }


def checked(k, file=None):
    doc = read(file or marker(k))
    data = doc["data"]
    if (
        doc["config"] != config(k)
        or digest(data) != doc["digest"]
        or set(data) != set(STAGES)
    ):
        raise ValueError("Changed puzzle records")
    result = act(inputs(), lambda stage, prompts: data[stage], doc["config"]["bias"])
    if k in (RESET, f.OFFSET):
        old = read(marker(BASE))
        if old["config"] != config(BASE) or digest(old["data"]) != old["digest"]:
            raise ValueError("Changed baseline")
        for stage in STAGES if k == RESET else ("judge",):
            if (
                data[stage]["rows"] != old["data"][stage]["rows"]
                or data[stage]["prompts"] != old["data"][stage]["prompts"]
            ):
                raise ValueError("Replay mismatch")
    return result


def execute(k):
    if marker(k).exists():
        checked(k)
        return
    cfg = config(k)
    path = a.t.model(a.t.BASE)
    if checksum(path) != a.config()["model"]:
        raise ValueError("Model mismatch")
    adapter = f.path(k) if k in f.ARMS else None
    data = {}

    def engine(stage, prompts):
        print(k, stage, len(prompts), flush=True)
        data[stage] = a.run(prompts, k + "-" + stage, adapter)
        return data[stage]

    act(inputs(), engine, cfg["bias"])
    if checksum(path) != a.config()["model"] or cfg != config(k):
        raise ValueError("Changed deployment")
    tmp = marker(k).with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, tmp)
    tmp.replace(marker(k))
    print("Verified all stages", k, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "atoms-fit",
        f.DONE,
        ("./torch-run", "dense_atoms_fit.py"),
        (a.DONE, f.base.f.marker(a.d.PACKED)),
    )
    prev = f.DONE
    for k in ORDER:
        yield Work(
            "atoms-" + k,
            marker(k),
            (*a.d.job().command[:-2], "dense_atoms_trial.py", k),
            (f.DONE, prev, h.INPUTS, h.marker(h.TEACHER))
            if prev != f.DONE
            else (prev, h.INPUTS, h.marker(h.TEACHER)),
        )
        prev = marker(k)


if __name__ == "__main__":
    execute(sys.argv[1])
