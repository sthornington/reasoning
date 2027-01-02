"""Separate native fitting failures from generalization failures after gate surgery."""

import math
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_reasoning_binding_edit as e
import dense_reasoning_protect_replay as baseline
from binding_portable import checksum
from width_study import read

t, c, b = e.t, e.d.c, e.b
SCRIPT = Path(__file__)
ARMS = (e.f.PRODUCT, e.f.DIRECT)
ROOT = e.ROOT / "fitted"


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Expected a new gate")
    return ROOT / (arm + ".json")


def config(arm):
    t.checked()
    return {
        "script": checksum(SCRIPT),
        "audit": checksum(baseline.SCRIPT),
        "fit": read(e.DONE)["digest"],
        "model": e.runtime().checked(arm, e.e.test.INITIAL)["model"],
        "arm": arm,
    }


def decode(raw, channels):
    if len(set(channels)) != e.f.COUNT or min(channels) < 0 or max(channels) >= e.f.H:
        raise ValueError("Wrong gate set")
    stride = 4 * c.width()
    moved = []
    # Keep the original probe output separate. Substitute the parent features
    # only for the edited slots in a scratch copy used for the equality check.
    clean = raw.with_suffix(".comparison")
    with t.DATA.open("rb") as parent, raw.open("rb") as edited, clean.open("wb") as out:
        for _ in range(t.N):
            before = parent.read(stride)
            current = bytearray(edited.read(stride))
            if len(current) != stride:
                raise ValueError("Short replay")
            moved.append(
                [struct.unpack_from("<f", current, 4 * j)[0] for j in channels]
            )
            for j in channels:
                current[4 * j : 4 * j + 4] = before[4 * j : 4 * j + 4]
            out.write(current)
        if edited.read(1):
            raise ValueError("Trailing observations")
    return {"scores": baseline.decode(clean), "moved": moved}


def checked(arm, file=None):
    data = b.ref.STORE.load(file or marker(arm), config(arm))
    if (
        set(data) != {"scores", "moved"}
        or len(data["scores"]) != t.N
        or len(data["moved"]) != t.N
        or any(
            len(row) != e.f.COUNT or not all(map(math.isfinite, row))
            for row in data["moved"]
        )
        or any(
            not 0 <= idx < 131072 or not math.isfinite(a + b)
            for idx, a, b in data["scores"]
        )
    ):
        raise ValueError("Malformed replay")
    return data


def results(arm):
    current = checked(arm)["scores"]
    labels = [label for _, label in t.requests()]
    return baseline.summarize(baseline.decode(t.DATA), current, labels)


def run(arm):
    dest = marker(arm)
    if dest.exists():
        return checked(arm)
    cfg = config(arm)
    prompts = "".join(
        " ".join(map(str, [len(ids), *ids, *c.config()["vocab"]])) + "\n"
        for ids, _ in t.requests()
    )
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        output = Path(tmp) / "scores"
        with e.runtime().temporary_model(arm) as (file, sha):
            if sha != cfg["model"]:
                raise ValueError("Wrong installed gate")
            subprocess.run(
                [t.unit().EXE, file, output], input=prompts, text=True, check=True
            )
        data = decode(output, e.checked()["channels"])
    ROOT.mkdir(exist_ok=True)
    b.ref.STORE.save(dest, cfg, data, lambda f: checked(arm, f))
    return checked(arm)


def jobs():
    from campaign import Work

    for arm in ARMS:
        yield Work(
            "reasoning-binding-replay-" + arm,
            marker(arm),
            ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, arm),
            (e.runtime().marker(arm, e.e.test.INITIAL), e.DONE),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
        print("Verified gated replay", sys.argv[1], results(sys.argv[1]))
