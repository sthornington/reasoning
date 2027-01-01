"""Frozen copy head under local spacing changes and matched token-count controls."""

import sys
from functools import cache
from pathlib import Path

import dense_three_address_trial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, tags = t.f, ("original", "after", "early", "space", "word")
ROOT = f.ROOT / "layout"
SCRIPT = Path(__file__)
READY = ROOT / "layout.json"
N = 144 * len(tags)


def modify(line, tag):
    if not t.pairs.PATTERN.fullmatch(line):
        raise ValueError("Wrong record")
    return {
        "original": line,
        "after": line[:-1] + "  .",
        "early": line.replace(" exhibit. Sample", " exhibit.  Sample"),
        "space": line.replace("Catalog card ", "Catalog card  "),
        "word": line.replace("Catalog card ", "Catalog card number "),
    }[tag]


def check_layout(seq, tag):
    if tag not in tags:
        raise ValueError("Unknown layout")
    if tag == "original":
        return seq.copy()
    offset, token = {
        "after": (3, 1032),
        "early": (-14, 1032),
        "space": (0, 1032),
        "word": (-1, 2782),
    }[tag]
    altered = seq.copy()
    for group in reversed(f.p.card_positions(seq)[:3]):
        altered.insert(group[0] + offset, token)
        if tag == "after":
            if altered[group[0] + 4] != 1626:
                raise ValueError("Unexpected record end")
            altered[group[0] + 4] = 18988
    return altered


def panel():
    original = t.pairs.checked()[72:]
    body = []
    for tag in tags:
        for base, (q, _, _) in zip(
            original, list(t.pairs.examples())[72:], strict=True
        ):
            lines = q["user"].splitlines()
            lines[1:4] = [modify(line, tag) for line in lines[1:4]]
            body.append(({**q, "user": "\n".join(lines)}, check_layout(base, tag)))
    return body


def layout_config():
    return {
        "script": checksum(SCRIPT),
        "base": read(t.pairs.READY)["digest"],
        "forms": digest(panel()),
    }


def validated(file=READY):
    expected = [seq for q, seq in panel()]
    if f.j.c.load(file, layout_config()) != expected:
        raise ValueError("Changed layout")
    return expected


def prepare():
    if READY.exists():
        return validated()
    from transformers import AutoTokenizer

    s = t.pairs.s
    tok = AutoTokenizer.from_pretrained(
        s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    rows = []
    for q, seq in panel():
        raw, _ = s.base.transfer.encode(tok, q)
        if raw != seq:
            raise ValueError("Spacing does not round-trip")
        rows.append(raw)
    ROOT.mkdir(parents=True, exist_ok=True)
    f.j.c.save(READY, layout_config(), rows, validated)
    print("Verified token insertions", len(rows), flush=True)


@cache
def inputs():
    raw = validated()
    supplied = [seq + t.pairs.s.WORDS[q["gold"]] + [1032] for q, seq in panel()]
    seq = raw + supplied
    if len(seq) != N or len(set(map(tuple, seq))) != N or max(map(len, seq)) >= 488:
        raise ValueError("Incomplete layout study")
    return seq


def marker(arm):
    if arm not in f.ORDER:
        raise ValueError("Invalid head")
    return ROOT / (arm + ".json")


def config(arm):
    return {
        "reference": read(t.marker(arm))["digest"],
        "head": t.config(arm),
        "layout": read(READY)["digest"],
        "driver": checksum(SCRIPT),
        "panel": digest(inputs()),
    }


def groups(items, i):
    if len(items) != N or i not in range(len(tags)):
        raise ValueError("Changed paired inputs")
    return tuple(items[k + i * 72 : k + (i + 1) * 72] for k in (0, N // 2))


def checked(arm, file=None):
    path = marker(arm)
    doc = t.j.c.load(file or path, config(arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Broken comparison")
    out = t.b.parse(raw.read_bytes(), N)
    ref = t.checked(arm)[0]
    if groups(out[0], 0) != (ref[72:144], ref[216:288]):
        raise ValueError("Original answers changed")
    if arm == f.RESET and out[0] != checked(f.BASE)[0]:
        raise ValueError("Failed layout rollback")
    return out


def run(arm):
    path = marker(arm)
    if path.exists():
        return checked(arm)
    cfg = config(arm)
    n, ref, files, _ = t.word.deployment(t.word.PLUS)
    verify = t.t.c.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs()
    tmp, sec = t.t.execute(
        n,
        files,
        seq + [seq[i] for i in t.b.d.source.repeats(N)],
        t.binary(t.MAIN),
        path,
        f.path(arm),
    )
    verify(ref, files)
    record = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(path.with_suffix(".bin"))
    t.j.c.save(path, cfg, record, lambda file: checked(arm, file))
    print("Verified copy under layout changes", arm, N, round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "address-layout-forms",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--address-layout"),
        (t.pairs.READY,),
    )
    deps = [t.marker(f.RESET), READY]
    for arm in f.ORDER:
        path = marker(arm)
        yield Work(
            "address-layout-" + arm,
            path,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            prepare()
        else:
            run(sys.argv[1])
