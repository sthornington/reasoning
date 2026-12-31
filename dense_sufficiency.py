"""Freeze a game-derived certainty signal and test on the other evidence domain."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_evidence_capture as evidence
import dense_probe_limit as teacher
from binding_portable import checksum
from skills_probe import digest
from width_study import read

game = teacher.p
cases = evidence.cases
cap = evidence.cap
FILES = evidence.FILES[:2]
ROOT = cases.ROOT / "sufficiency"
READY = ROOT / "inputs.json"
SEED = 1733931
TRAIN = 96
N = 288
REPLAY = [12 * i + i % 12 for i in range(24)]
c = game.c


def items():
    data, _ = teacher.checked()
    rows = data["2048"]["rows"]
    initial = list(game.tasks())
    tables = set()
    for train, qs in [(True, initial), (False, list(game.tasks(8, SEED, True)))]:
        for i, ((board, goal, label), (system, user), expected) in enumerate(qs):
            if label == "open":
                continue
            table, _rest = user.split("\nRequested bit: ")
            if goal == "X" and label == "A":
                key = tuple(sorted(table.splitlines()[1:]))
                if key in tables:
                    raise ValueError("Reused board")
                tables.add(key)
            if train:
                text, _, complete = rows[i]
                answers = game.decode(text, label)
                if not complete or answers != expected:
                    raise ValueError("Unreliable teacher supervision")
            else:
                answers = expected
            for echo, value in enumerate(answers):
                prompt = (
                    table
                    + f"\nRequested bit: {goal}. Probe {label} returned {echo}. Is the requested bit now certain? Reply YES or NO."
                )
                yield (
                    (board + (0 if train else 4), goal, label, echo),
                    system,
                    prompt,
                    int(value != "?"),
                )
    if len(tables) != 12:
        raise ValueError("Incorrect board count")


def config():
    return {
        "source": checksum(Path(__file__)),
        "tokenizer": checksum(Path(cases.base.transfer.__file__)),
        "teacher": read(teacher.DONE)["digest"],
        "tasks": digest(list(items())),
    }


def validate(tokens):
    if len(tokens) != N or len({tuple(x) for x in tokens}) != N:
        raise ValueError("Missing prompts")
    for i, (seq, (key, _, _, _)) in enumerate(zip(tokens, items(), strict=True)):
        b, g, l, e = key
        if i != 24 * b + game.GOALS.index(g) * 12 + game.LABELS.index(l) * 4 + e:
            raise ValueError("Unexpected goal order")
        if (
            seq[:2] != [1, 17]
            or seq[-4:] != [34, 35, 6566, 1058]
            or not 8 < len(seq) <= 512
            or any(type(t) != int or not 0 <= t < 131072 for t in seq)
        ):
            raise ValueError("Invalid tokens")
        if g == "X":
            cases.changed(seq, tokens[i + 12])
    return tokens


def checked(path=READY):
    return validate(c.load(path, config()))


def prepare():
    if READY.is_file():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        cases.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    prompts = [
        cases.base.transfer.encode(tok, {"system": s, "user": u, "gold": "YES"})[0]
        for _, s, u, _ in items()
    ]
    validate(prompts)
    ROOT.mkdir(parents=True, exist_ok=True)
    c.save(READY, config(), prompts, checked)
    print("Verified game prompts and matched goals", len(prompts), flush=True)


def requests():
    prompts = checked()
    for x in prompts + [prompts[i] for i in REPLAY]:
        yield x, "-"


@cache
def capture(k):
    if k not in FILES:
        raise ValueError("Unexpected recipient")
    study = cap.parent.isolated(cap)
    study.N = N + len(REPLAY)
    study.REPLAY = REPLAY
    study.cases = SimpleNamespace(ROOT=ROOT, READY=READY)
    study.requests = requests
    mod = study.stage(k)
    previous = mod.config

    def cfg(name):
        original, files = previous(name)
        return {**original, "game": config()}, files

    mod.config = cfg
    return study


def jobs():
    from campaign import Work

    yield Work(
        "game-certainty-inputs",
        READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--game-certainty"),
        (teacher.DONE,),
    )
    for k in FILES:
        yield Work(
            "game-certainty-" + k,
            capture(k).stage(k).marker(k),
            (*cap.d.CMD[:-1], "dense_sufficiency.py", k),
            (READY, cap.stage(k).marker(k)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            prepare()
        else:
            k = sys.argv[1]
            capture(k).stage(k).capture(k)
            capture(k).check(k)
            print("Verified matched features", k, len(REPLAY), flush=True)
