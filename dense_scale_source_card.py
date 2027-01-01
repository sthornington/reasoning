"""Vary one irrelevant record, its placement and its format at fixed length."""

import math
import sys
from functools import cache
from pathlib import Path

import dense_scale_source_trial as s
import mac_core
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, g, states = s.f, s.g, s.states
h, j = f.d.h, f.j
SCRIPT = Path(__file__)
ROOT = s.ROOT / "card"
TOK = ROOT / "inputs.json"
READY = ROOT / "scores.json"
ROWS = 72
HELD, REAL = "Held", "Search B"
MODES = "two", "card first", "note first", "card last", "note last"
N = ROWS * 2 * len(MODES)
DUP = tuple(range(0, N, 24))


def cases():
    for i, q in enumerate(states.panel()):
        if i < states.HALF or not q["contrast"] or i % 8 > 2:
            continue
        lines = q["user"].splitlines()
        extra = lines.pop(1)
        yield HELD, q["system"], lines, extra, int(i % 8 == 2), i

    cat = read(g.h.x.h.SNAPSHOT)
    for i, q in enumerate(g.panel()):
        if q["condition"] not in ("wrong", "measurement", "mismatch"):
            continue
        system, user = g.render(q, [], cat)
        lines = user.splitlines()
        extra = next(
            g.book.CARDS[(i + offset) % 12]
            for offset in range(12)
            if g.book.TOPICS[(i + offset) % 12] not in (q["name"], *q["others"])
            and g.book.MONTHS[g.book.TOPICS[(i + offset) % 12]] not in user
        )
        yield REAL, system, lines, extra, int(q["need"] == "web"), i


def variants(system, lines, extra):
    if (
        len(lines) != 5
        or any(" Catalog card " not in l for l in lines[1:3])
        or not lines[3].startswith("USGS ")
        or extra.split()[0] in " ".join(lines)
        or extra.split(" month ")[1].split(".")[0] in " ".join(lines)
    ):
        raise ValueError("Unexpected or relevant additional card")
    note = extra.replace(" exhibit. Sample month ", " building. Repair date ").replace(
        ". Catalog card ", ". Service note "
    )
    if note == extra or "Catalog card" in note:
        raise ValueError("Missing format control")

    def form(lines):
        return mac_core.render(system, "\n".join(lines))

    return [
        form(lines),
        *(
            form([*lines[:i], record, *lines[i:]])
            for i in (1, 3)
            for record in (extra, note)
        ),
    ]


def config():
    return {
        "pairs": digest(list(cases())),
        "driver": checksum(SCRIPT),
        "original": read(states.READY)["digest"],
        "vocab": checksum(states.tokenizer_path() / "tokenizer.json"),
        "renderer": checksum(Path(mac_core.__file__)),
    }


def checked_tokens(file=TOK):
    seq = j.c.load(file, config())
    refs = states.checked()
    if len(seq) != N or len(set(map(tuple, seq))) != N:
        raise ValueError("Duplicate or missing card prompts")
    for i, (name, _, _, _, gold, k) in enumerate(cases()):
        a, b, c, d, e = seq[5 * i : 5 * i + 5]
        if len(a) >= len(b) or len({len(t) for t in (b, c, d, e)}) != 1:
            raise ValueError("Length mismatch")
        if any(
            t[:2] != [1, 17] or t[-4:] != [34, 35, 6566, 1058] or len(t) > 512
            for t in (a, b, c, d, e)
        ):
            raise ValueError("Changed template")
        if name == HELD and refs[k] != [b, s.SOURCES[gold]]:
            raise ValueError("Original prompt changed")
        if name != (HELD if i < ROWS else REAL):
            raise ValueError("Different panel")
    return seq


def encode():
    from tokenizers import Tokenizer

    if TOK.is_file():
        return checked_tokens()
    ROOT.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(states.tokenizer_path() / "tokenizer.json"))
    seq = [
        tok.encode(q, add_special_tokens=False).ids
        for _, system, lines, extra, _, _ in cases()
        for q in variants(system, lines, extra)
    ]
    j.c.save(TOK, config(), seq, checked_tokens)
    print("Verified length and relevance checks", len(seq), flush=True)


@cache
def stage():
    z = h.isolated()
    z.ROOT = ROOT
    z.N = N
    z.DUP = DUP
    z.ORDER = (f.d.SOURCE,)
    z.exe = h.stage().exe
    z.marker = lambda m: READY
    z.deployment = lambda m: f.deployment(f.ZERO)

    def examples():
        seq = checked_tokens()
        return seq + [seq[i] for i in DUP]

    def cfg(m):
        return {
            "driver": checksum(SCRIPT),
            "model": f.deployment(f.ZERO)[1],
            "native": h.built(),
            "input": read(TOK)["digest"],
            "guide": read(s.marker(s.MATCHED, f.GUIDE))["digest"],
        }

    validate = z.validate

    def verify(m, file):
        validate(m, file)
        decode(file, z.stride(m))

    z.validate = verify
    z.examples, z.config = examples, cfg
    return z


def winners():
    z = stage()
    m = f.d.SOURCE
    z.checked(m, verify=True)
    return decode(READY.with_suffix(".bin"), z.stride(m))


def decode(path, stride):
    rec = f.c.trace.REC
    rows = []
    with path.open("rb") as stream:
        for i in range(N):
            stream.seek((i + 1) * stride - rec.size)
            values = rec.unpack(stream.read(rec.size))
            if not all(map(math.isfinite, values)):
                raise ValueError("Invalid logits")
            rows.append(f.c.trace.winner(values))
    if rows[1 : ROWS * 5 : 5] != [v[0][1] for v in s.checked(s.MATCHED, f.GUIDE)]:
        raise ValueError("Original held winners changed")
    return rows


def jobs():
    from campaign import Work

    yield Work(
        "source-card-input",
        TOK,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--source-card-ids"),
        (states.READY,),
    )
    yield Work(
        "source-card-test",
        READY,
        (*j.c.d.job().command[:-2], SCRIPT.name, "test"),
        (TOK, h.BUILD, s.marker(s.MATCHED, f.GUIDE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "tokens":
            encode()
        elif sys.argv[1] == "test":
            stage().run(f.d.SOURCE)
            print("Verified original choices", len(winners()), flush=True)
        else:
            raise ValueError("Unexpected condition")
