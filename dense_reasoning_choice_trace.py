"""Measure vocabulary competition on the deployed student's training histories."""

import hashlib
import subprocess
from collections import Counter
from functools import cache
from pathlib import Path

import dense_reasoning_transport_trace as t
import rule_timed
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = t.ROOT / "choice"
SRC = ROOT / "choices.cpp"
EXE = ROOT / "readout"
DATA = ROOT / "readout.bin"
DONE = ROOT / "verified.json"
p, b, r, e = t.pack, t.b, t.r, t.probe.runtime
EOS, TOP = 2, 8


def targets(rows):
    # Consecutive prefixes within one completion differ by one token.
    # The fit checks every position independently against the teacher tokenizer.
    return [
        v[-1] if v[:-1] == u else EOS
        for u, v in zip(rows, [*rows[1:], [EOS]], strict=True)
    ]


@cache
def config():
    t.checked()
    ids = Counter(targets(t.ids_checked()))
    if ids[EOS] != 336 or len(ids) != 11 or sum(ids.values()) != t.STEPS:
        raise ValueError("Changed completion inventory")
    return {
        "script": checksum(SCRIPT),
        "previous": read(t.DONE)["digest"],
        "vocab": sorted(ids),
        "top": TOP,
    }


def source():
    origin = t.source()
    tag = '        verify(bool(out),"Missing training activation");'
    if origin.count(tag) != 1:
        raise ValueError("Unknown capture driver")
    return origin.replace(
        tag,
        """        out.write(reinterpret_cast<const char *>(tap.h.data()),sizeof(State));
        // All logits are computed before reading the same vocabulary on each row.
        for (int k=0;k<11;++k) {
            int id;
            verify(bool(std::cin>>id) && id>=0 && id<Vocab,"Invalid probe");
            out.write(reinterpret_cast<const char *>(&result[id]),sizeof(float));
        }
        for (int k=0;k<8;++k) {
            auto v=std::max_element(result.begin(),result.end());
            float item[]={float(v-result.begin()),*v};
            out.write(reinterpret_cast<const char *>(item),sizeof(item));
            *v=-INFINITY;
        }
"""
        + tag,
    )


def width():
    return r.WIDTH + p.W + len(config()["vocab"]) + TOP * 2


def validate_x(file):
    if file.stat().st_size != 4 * t.STEPS * width():
        raise ValueError("Truncated competition data")
    h = hashlib.sha256()
    with file.open("rb") as f:
        for _ in range(t.STEPS):
            h.update(f.read(4 * width())[: 4 * r.WIDTH])
    if h.hexdigest() != checksum(t.DATA):
        raise ValueError("Training replay changed")


def checked(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    if SRC.read_text() != source() or data != {
        "program": checksum(EXE),
        "values": checksum(DATA),
    }:
        raise ValueError("Changed competition capture")
    validate_x(DATA)
    return data


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    ROOT.mkdir(exist_ok=True)
    SRC.write_text(source())
    rule_timed.build(SRC, EXE)
    tmp = DATA.with_suffix(".partial")
    lines = "".join(
        " ".join(map(str, [len(row), *row, *cfg["vocab"]])) + "\n"
        for row in t.ids_checked()
    )
    with e.temporary_model(e.BASE) as (model, sha):
        if sha != t.probe.config()["models"][e.BASE]:
            raise ValueError("Wrong source model")
        subprocess.run([EXE, model, tmp], input=lines, text=True, check=True)
    validate_x(tmp)
    tmp.replace(DATA)
    data = {"program": checksum(EXE), "values": checksum(DATA)}
    b.ref.STORE.save(DONE, cfg, data, checked)
    return checked()


def job():
    from campaign import Work

    return Work(
        "reasoning-choice-trace",
        DONE,
        ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name),
        (t.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
        print("Verified competition across", t.STEPS, "steps")
