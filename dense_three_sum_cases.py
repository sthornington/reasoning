"""Move cutoff changes into the subtrahend, preserving each comparison exactly."""

import re
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_boundary_teacher as direct
import dense_three_transport as first
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit = first.fit
roles = fit.teacher.roles.data
base = roles.cases
s = base.s
ROOT = fit.ROOT / "sum"
TRAIN = ROOT / "calibration.json"
WEIGHTS = ROOT / "files.json"
READY = ROOT / "inputs.json"
DEST = ROOT / "teacher.json"
STATE = ROOT / "capture.json"
N = roles.capture.N
PATTERN = re.compile(
    r"^Shelf (\w+) held (\d+) parts\. Shelf (\w+) held (\d+) parts\. A worker removed (\d+) parts from each shelf\. Are there (at least|less than) (\d+) parts left on shelf (\w+)\? (.+)$"
)


def transform(qs):
    index = {q.uid: q for q in qs}
    if len(index) != len(qs):
        raise ValueError("Duplicate question")
    out = []
    for q in qs:
        target = index[q._replace(limit=1).uid]
        m = PATTERN.fullmatch(q.prompt)
        mid = PATTERN.fullmatch(target.prompt)
        if (
            q.kind != "inventory"
            or not m
            or not mid
            or m[8] != m[1 + 2 * q.query]
            or any(m[i] != mid[i] for i in range(1, 10) if i != 7)
        ):
            raise ValueError("Changed record or question")
        old, cut, new = map(int, (m[5], m[7], mid[7]))
        amount = old + cut - new
        if not 0 < amount < min(int(m[2]), int(m[4])) or amount + new != old + cut:
            raise ValueError("Invalid removal")
        text = target.prompt[: mid.start(5)] + str(amount) + target.prompt[mid.end(5) :]
        if (q.prompt == text) != (q.limit == 1):
            raise ValueError("Unintended overlap")
        out.append(q._replace(prompt=text))
    if len({q.prompt for q in out}) != len(qs):
        raise ValueError("Repeated shifted request")
    return out


@cache
def original(training):
    if training:
        return [q for q in roles.questions() if q.kind == "inventory"]
    return [
        q
        for q in first.data.trial.stage(first.PANEL).cases.questions()
        if q.kind == "inventory"
    ]


@cache
def questions(training=False):
    seq = transform(original(training))
    if len(seq) != N:
        raise ValueError("Wrong subject count")
    return seq


def source(training):
    if training:
        return roles.inputs()
    return first.data.trial.stage(first.PANEL).cases


def config(training):
    return {
        "driver": checksum(SCRIPT),
        "training": training,
        "prior": read(source(training).READY)["digest"],
        "parent": read(fit.READY if training else WEIGHTS)["digest"],
        "tokenizer": base.config()["tokenizer"],
        "inputs": digest([q.prompt for q in questions(training)]),
    }


@cache
def validate(training, file):
    ids = fit.teacher.store.load(file, config(training))
    qs = questions(training)
    previous = source(training)
    old = {
        q.uid: seq
        for q, seq in zip(previous.questions(), previous.checked(), strict=True)
        if q.kind == "inventory"
    }
    lookup = {q.uid: seq for q, seq in zip(qs, ids, strict=True)}
    if len(set(map(tuple, ids))) != N or set(old) != set(lookup):
        raise ValueError("Missing original input")
    seen = set(map(tuple, old.values()))
    for q, seq in zip(qs, ids, strict=True):
        if (
            seq[:2] != [1, 17]
            or len(seq) >= 488
            or min(seq) < 0
            or max(seq) >= 131072
            or (q.limit == 1) != (seq == old[q.uid])
            or (tuple(seq) in seen) != (q.limit == 1)
        ):
            raise ValueError("Unexpected baseline overlap")
        alt = lookup[q._replace(query=1 - q.query).uid]
        if (
            len(alt) != len(seq)
            or sum(a != b for a, b in zip(alt, seq, strict=True)) != 1
        ):
            raise ValueError("Changed request token")
    if not training:
        used = set(map(tuple, validate(True, TRAIN))) | set(
            map(tuple, roles.inputs().checked())
        )
        if used.intersection(map(tuple, ids)):
            raise ValueError("Calibration input on test")
    return ids


def checked(file=READY):
    return validate(False, file)


def prepare(training):
    path = TRAIN if training else READY
    if path.is_file():
        return validate(training, path)
    from transformers import AutoTokenizer

    enc = base.prior.data.span.c.s
    tok = AutoTokenizer.from_pretrained(
        enc.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )

    def encode(q):
        return enc.base.transfer.encode(
            tok, {"user": q.prompt, "system": s.SYSTEM, "gold": q.answer}
        )[0]

    seq = [encode(q) for q in questions(training)]
    if seq != [encode(q._replace(answer="ignored")) for q in questions(training)]:
        raise ValueError("Answer leakage")
    ROOT.mkdir(parents=True, exist_ok=True)
    fit.teacher.store.save(
        path, config(training), seq, lambda file: validate(training, file)
    )
    print("Verified removal sweep", training, len(seq), flush=True)


@cache
def recorder():
    z = isolated(roles.capture)
    z.READY = STATE
    z.data = SimpleNamespace(
        TRAIN="shift", checked=lambda: {"shift": validate(True, TRAIN)}
    )
    z.config = lambda: {
        **roles.capture.config(),
        "extension": checksum(SCRIPT),
        "shift": read(TRAIN)["digest"],
    }
    check = z.checked
    z.checked = lambda file=STATE: check(file)
    return z


@cache
def reference():
    z = isolated(direct)
    z.SCRIPT, z.DEST, z.cases = SCRIPT, DEST, sys.modules[__name__]
    return z.reference()


def jobs():
    from campaign import Work

    cmd = ("flock", ".local/budget-export.lock", "./run-block-cut", "--sum-cases")
    yield Work("sum-inputs", TRAIN, (*cmd, "train"), (fit.READY, roles.READY))
    yield Work(
        "sum-capture",
        STATE,
        (*fit.t.j.c.d.job().command[:-2], SCRIPT.name, "capture"),
        (TRAIN, roles.capture.BUILD, roles.capture.READY),
    )
    yield Work(
        "sum-exam",
        READY,
        (*cmd, "test"),
        (TRAIN, WEIGHTS, first.data.trial.fresh.READY),
    )
    yield Work(
        "sum-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (READY, first.data.trial.fresh.DEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        if arm in ("train", "test"):
            prepare(arm == "train")
        elif arm == "capture":
            recorder().run()
        elif arm == "teacher":
            reference().run()
        else:
            raise ValueError("Unknown operand change")
