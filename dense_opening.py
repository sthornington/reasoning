"""Choose one constant first work token from fitting prompts, with no answer labels."""

import math
import tempfile
from array import array
from collections import Counter
from pathlib import Path

import dense_fork as fork
import dense_system as s
from binding_portable import checksum
from width_study import read

t, old, z = fork.t, fork.old, fork.z
ROOT = t.ROOT / "opening"
DONE = ROOT / "selection.json"
FULL, OTHER, RESET = ARMS = ("common", "alternate", "reset")
VOCAB = 131072


def mode(tokens):
    count = Counter(tokens)
    return min(count, key=lambda x: (-count[x], x))


def select(fit):
    if len(fit) != 96 or any(a == b for a, b in fit):
        raise ValueError("Incomplete fitting choices")
    first = mode(a for a, b in fit)
    second = mode(b if a == first else a for a, b in fit)
    if {first, second} & {0, 1, 2, 34, 35} or first == second:
        raise ValueError("Not distinct work tokens")
    return [first, second]


def ranking(path):
    if path.stat().st_size != 256 * VOCAB * 4:
        raise ValueError("Unexpected prediction count")
    with path.open("rb") as stream:
        for _ in range(256):
            scores = array("f")
            scores.fromfile(stream, VOCAB)
            first = scores.index(max(scores))
            scores[first] = -math.inf
            second = scores.index(max(scores))
            yield (first, second)


def analyze(ranks):
    stream = iter(ranks)
    fitting = [next(stream) for _ in range(t.N)]
    first, second = select(fitting)
    held = [next(stream) for _ in range(128)]
    if list(stream) != fitting[:32]:
        raise ValueError("Changed calibration choices")
    return {
        "tokens": [first, second],
        "votes": [
            sum(a == first for a, b in fitting),
            sum((b if a == first else a) == second for a, b in fitting),
        ],
        "held": [sum(a == k for a, b in held) for k in (first, second)],
        "unique": [len({a for a, b in rows}) for rows in (fitting, held)],
    }


def config():
    return {
        "driver": checksum(Path(__file__)),
        "binary": s.built(),
        "files": s.files(s.WIDE)[1],
        "panel": t.lock()["digest"],
        "inputs": read(t.INPUTS)["digest"],
        "exchange": read(fork.DONE)["digest"],
    }


def checked(path=DONE):
    data = t.c.load(path, config())
    if (
        len(set(data["tokens"])) != 2
        or len(data["tokens"]) != 2
        or any(not 3 <= x < VOCAB or x in (34, 35) for x in data["tokens"])
        or len(data["votes"]) != 2
        or any(not 1 <= n <= 96 for n in data["votes"])
        or len(data["held"]) != 2
        or sum(data["held"]) > 128
        or min(data["held"]) < 0
        or len(data["unique"]) != 2
        or not 1 <= data["unique"][0] <= 96
        or not 1 <= data["unique"][1] <= 128
    ):
        raise ValueError("Bad opening calibration")
    return data


def run():
    if DONE.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    panel = t.study()
    paths = s.verify(s.WIDE)
    if tuple(paths) != tuple(old.setup(z.START, panel)[-1]):
        raise ValueError("Different student")
    if any(r[0:2] != [0, 1] for r in fork.checked()):
        raise ValueError("Expected first position")
    ids = [tokens for tokens, _, _ in panel[1]]
    if len(ids) != 224 or any(row[-1] != 34 for row in ids) or t.N != 96:
        raise ValueError("Wrong prompts")
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        logits = Path(temp) / "scores.f32"
        s.call(paths, ("measure", "-", logits), ids + ids[:32], ROOT / "native.log")
        data = analyze(ranking(logits))
    if s.verify(s.WIDE) != paths or config() != cfg:
        raise ValueError("Deployment drift")
    t.c.save(DONE, cfg, data, checked)
    print(
        "Verified opening counts",
        data["votes"],
        data["held"],
        data["unique"],
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "opening-choice",
        DONE,
        (*t.c.d.job().command[:-2], "dense_opening.py"),
        (s.READY, fork.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
