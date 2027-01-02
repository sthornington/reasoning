"""Trace how a different scanner instruction propagates to the final gate inputs."""

import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_reasoning_binding_edit as e
import rule_timed
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
g, c = e.g, e.capture
ROOT = e.ROOT / "wording"
SRC, EXE = ROOT / "observe.cpp", ROOT / "observe"
DATA, DONE = ROOT / "observed.bin", ROOT / "complete.json"
N = 288


def source():
    raw = c.source()
    if raw.count(f"row<{c.N}") != 1:
        raise ValueError("Unexpected pre-gate capture length")
    return raw.replace(f"row<{c.N}", f"row<{N}")


@cache
def records():
    inputs = e.e.s.checked()
    rows = []
    for panel in e.e.test.PANELS:
        sample = e.e.test.cohort(panel)
        original = None
        for form in g.b.FORMS:
            cases = [case for case in sample.panel(form) if case.skill == g.q.PLAY]
            pairing = [
                (
                    v.pair,
                    v.version,
                    v.move,
                    v.observation,
                    v.target,
                    g.RULE.findall(v.user),
                )
                for v in cases
            ]
            if original is None:
                original = pairing
            if (
                pairing != original
                or len(cases) != 48
                or any(
                    [letter for _, letter in rules] != ["A", "B"]
                    for *_, rules in pairing
                )
            ):
                raise ValueError("Unmatched games")
            rows.extend(
                (inputs[g.q.follow(v)], 1 if v.target == "A" else -1) for v in cases
            )
    trained = set(map(tuple, c.sequences()))
    if len(rows) != N or len({tuple(key) for key, _ in rows} - trained) != N:
        raise ValueError("Reused case")
    return rows


@cache
def config():
    return {
        "code": checksum(SCRIPT),
        "trace": read(c.DONE)["digest"],
        "inputs": e.b.digest(records()),
        "file": g.model_id(e.PARENT),
        "edit": read(e.DONE)["digest"],
    }


def checked(file=None):
    doc = e.b.ref.STORE.load(file or DONE, config())
    if (
        SRC.read_text() != source()
        or doc != {"exe": checksum(EXE), "values": checksum(DATA)}
        or DATA.stat().st_size != 4 * N * e.f.W
    ):
        raise ValueError("Different observations")
    return doc


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    ROOT.mkdir(exist_ok=True)
    SRC.write_text(source())
    rule_timed.build(SRC, EXE)
    prompts = "".join(
        " ".join(map(str, [len(seq), *seq])) + "\n" for seq, _ in records()
    )
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        raw = Path(tmp) / "rows"
        with e.m.runtime().temporary_model(e.PARENT) as (file, sha):
            if sha != cfg["file"]:
                raise ValueError("Changed GGUF")
            subprocess.run([EXE, file, raw], input=prompts, text=True, check=True)
        if raw.stat().st_size != 4 * N * (e.f.H + e.f.W):
            raise ValueError("Short capture")
        with raw.open("rb") as fp, DATA.open("wb") as saved:
            for _ in range(N):
                fp.seek(4 * e.f.H, 1)
                saved.write(fp.read(4 * e.f.W))
    e.b.ref.STORE.save(
        DONE, cfg, {"exe": checksum(EXE), "values": checksum(DATA)}, checked
    )
    return checked()


def job():
    from campaign import Work

    return Work(
        "reasoning-binding-wording",
        DONE,
        ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name),
        (
            e.DONE,
            *(e.runtime().marker(e.f.PRODUCT, panel) for panel in e.e.test.PANELS),
        ),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
        print("Verified matched observations", N)
