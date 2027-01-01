"""Capture new development states after reversing record order or numerical evidence."""

import sys
from functools import cache
from pathlib import Path

import dense_three_compare_trial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

e, c, f = t.e, t.c, t.f
ROOT = t.ROOT / "guard"
SCRIPT = Path(__file__)
FORMS = ROOT / "forms.json"
READY = ROOT / "states.json"
d = f.p.d
N = 384
REPEATS = (0, 31, 54, 113, 191, 192, 250, 383)
STRIDE = 4 * (e.D + 3)


def variants():
    for i, q in enumerate(c.s.panel()):
        if i >= 384:
            break
        if not q["contrast"] or q["step"] not in c.s.STEPS[:4]:
            continue
        lines = q["user"].splitlines()
        for pos in (0, 1):
            changed = lines.copy()
            changed[1 + pos], changed[3] = changed[3], changed[1 + pos]
            new = {**q, "user": "\n".join(changed)}
            if c.cmd.command(new) != c.cmd.command(q):
                raise ValueError("Order changed truth")
            yield i, new, pos


def forms_config():
    return {
        "driver": checksum(SCRIPT),
        "subjects": read(c.s.READY)["digest"],
        "panel": digest(list(variants())),
        "comparison": read(c.READY)["digest"],
    }


def validate(rows):
    earlier = c.s.checked()
    if len(rows) != 192:
        raise ValueError("Unexpected number of rearrangements")
    for (i, q, pos), seq in zip(variants(), rows, strict=True):
        old = earlier[i][0]
        groups = f.p.card_positions(old)
        start = groups[0][0] - 17
        a, b = start + pos * 21, start + 42
        expect = old.copy()
        expect[a : a + 21], expect[b : b + 21] = old[b : b + 21], old[a : a + 21]
        if expect != seq or seq == old or q["index"] >= 12:
            raise ValueError("Wrong record boundaries")
    return rows


def checked_forms(file=FORMS):
    return validate(c.j.c.load(file, forms_config()))


def prepare():
    if FORMS.exists():
        return checked_forms()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    seq = [c.s.base.transfer.encode(tok, q)[0] for i, q, pos in variants()]
    validate(seq)
    ROOT.mkdir(parents=True, exist_ok=True)
    c.j.c.save(FORMS, forms_config(), seq, checked_forms)
    print("Reordered training records", len(seq), flush=True)


@cache
def inputs():
    data = checked_forms() + [q for q, y in c.checked()[: c.TRAIN]]
    if (
        len(data) != N
        or len(set(map(tuple, data))) != N
        or set(map(tuple, data)) & set(map(tuple, t.inputs()))
        or max(map(len, data)) >= 488
    ):
        raise ValueError("Duplicate or held example")
    return data


def config():
    return {
        "runner": d.built(),
        "model": t.base.word.deployment(t.base.word.PLUS)[1],
        "forms": read(FORMS)["digest"],
        "script": checksum(SCRIPT),
        "inputs": digest(inputs()),
        "vector": t.b.checked_files()["vectors"][
            t.base.word.deployment(t.base.word.PLUS)[3]
        ],
    }


def checked(file=READY):
    doc = c.j.c.load(file, config())
    path = READY.with_suffix(".bin")
    if (
        checksum(path) != doc["sha"]
        or not 0 < doc["seconds"] < 1800
        or path.stat().st_size != (N + len(REPEATS)) * STRIDE + t.b.STATS.size
    ):
        raise ValueError("Invalid capture")
    with path.open("rb") as h:
        for k, i in enumerate(REPEATS, N):
            h.seek(k * STRIDE)
            row = h.read(STRIDE)
            h.seek(i * STRIDE)
            if h.read(STRIDE) != row:
                raise ValueError("Inconsistent duplicate")
    return path


def run():
    if READY.exists():
        return checked()
    cfg = config()
    n, ref, files, v = t.base.word.deployment(t.base.word.PLUS)
    verify = t.t.c.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs()
    tmp, sec = t.t.execute(
        n, files, seq + [seq[i] for i in REPEATS], d.binary(n), READY, t.b.vector(v)
    )
    verify(ref, files)
    record = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(READY.with_suffix(".bin"))
    c.j.c.save(READY, cfg, record, checked)
    print("Verified alternative evidence positions", N, round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "compare-guard-forms",
        FORMS,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--compare-guard"),
        (c.READY, c.s.READY),
    )
    yield Work(
        "compare-guard-states",
        READY,
        (*t.j.c.d.job().command[:-2], SCRIPT.name, "capture"),
        (d.BUILD, FORMS, t.marker(e.CROSS)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            prepare()
        else:
            run()
