"""Replay the fitted prompts in llama.cpp and check what the rounded edit moved."""

import math
import struct
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_reasoning_protection as k
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
t, c = k.t, k.f.c


def marker(arm):
    if arm not in k.ARMS:
        raise ValueError("Unknown deployment")
    return k.ROOT / "replay" / (arm + ".json")


def config(arm):
    t.checked()
    info = k.runtime().checked(arm, k.e.test.INITIAL)
    return {
        "script": checksum(SCRIPT),
        "parent": read(t.DONE)["digest"],
        "fit": read(k.DONE)["digest"],
        "arm": arm,
        "model": info["model"],
    }


def decode(file):
    """Verify the incoming activation bytes and read actual top-1 and exit logits."""
    vocab = c.config()["vocab"]
    labels = t.requests()
    ab = [vocab.index(label) for _, label in labels[:2]]
    stride = 4 * c.width()
    fields = struct.Struct(f"<{len(vocab) + 2 * c.TOP}f")
    if file.stat().st_size != t.N * stride:
        raise ValueError("Invalid replay length")
    result = []
    with file.open("rb") as candidate, t.DATA.open("rb") as parent:
        for _ in range(t.N):
            row = candidate.read(stride)
            if row[: 4 * k.r.WIDTH] != parent.read(stride)[: 4 * k.r.WIDTH]:
                raise ValueError("Input to the weight edit changed")
            data = fields.unpack_from(row, stride - fields.size)
            logits, top = data[: len(vocab)], data[len(vocab) :]
            ids, scores = top[::2], top[1::2]
            if (
                not all(math.isfinite(v) for v in data)
                or len(set(ids)) != c.TOP
                or not all(i.is_integer() and 0 <= i < 131072 for i in ids)
                or any(x < y for x, y in pairwise(scores))
                or max(logits) > scores[0]
                or any(
                    i in vocab and logits[vocab.index(i)] != score
                    for i, score in zip(ids, scores, strict=True)
                )
            ):
                raise ValueError("Bad native scores")
            result.append([int(ids[0]), logits[ab[0]], logits[ab[1]]])
    return result


def summarize(parent, current, labels):
    if not len(parent) == len(current) == len(labels) == t.N:
        raise ValueError("Incomplete replay")
    # Exit rows are [wording, layout, room, signal], then their stops, then scans.
    groups = {
        "A first": [i for i in range(t.EXIT) if i // 48 % 4 in (0, 3)],
        "B first": [i for i in range(t.EXIT) if i // 48 % 4 in (1, 2)],
        "stop": range(t.EXIT, 2 * t.EXIT),
        "scanner": range(2 * t.EXIT, t.N),
    }
    if sorted(i for rows in groups.values() for i in rows) != list(range(t.N)):
        raise ValueError("Incomplete history partition")
    results = {}
    for key, rows in groups.items():
        old = {i for i in rows if parent[i][0] == labels[i]}
        new = {i for i in rows if current[i][0] == labels[i]}
        changes = [i for i in rows if current[i][0] != parent[i][0]]
        drift = [current[i][j] - parent[i][j] for i in rows for j in (1, 2)]
        results[key] = [
            len(rows),
            len(old),
            len(new),
            len(old - new),
            len(new - old),
            len(changes),
            math.sqrt(sum(x * x for x in drift) / len(drift)),
            max(map(abs, drift)),
        ]
    return results


def checked(arm, file=None):
    doc = k.b.ref.STORE.load(file or marker(arm), config(arm))
    if len(doc) != t.N or any(
        len(x) != 3
        or type(x[0]) != int
        or not 0 <= x[0] < 131072
        or not all(math.isfinite(v) for v in x[1:])
        for x in doc
    ):
        raise ValueError("Incomplete native results")
    return doc


def replay(arm):
    dest = marker(arm)
    if dest.exists():
        return checked(arm)
    cfg = config(arm)
    vocab = c.config()["vocab"]
    prompts = "".join(
        " ".join(map(str, [len(tokens), *tokens, *vocab])) + "\n"
        for tokens, _ in t.requests()
    )
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        output = Path(tmp) / "scores"
        with k.runtime().temporary_model(arm) as (file, sha):
            if sha != cfg["model"]:
                raise ValueError("Different student from free generation")
            subprocess.run(
                [t.unit().EXE, file, output], input=prompts, text=True, check=True
            )
        doc = decode(output)
    dest.parent.mkdir(exist_ok=True)
    k.b.ref.STORE.save(dest, cfg, doc, lambda f: checked(arm, f))
    return checked(arm)


def jobs():
    from campaign import Work

    for arm in k.ARMS:
        yield Work(
            f"reasoning-protect-replay-{arm}",
            marker(arm),
            ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, arm),
            (k.runtime().marker(arm, k.e.test.INITIAL), t.DONE, k.DONE),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        result = replay(sys.argv[1])
        print("Verified native replay", sys.argv[1], len(result))
