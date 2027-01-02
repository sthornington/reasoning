"""Keep every possible ASCII BPE merge without using any observed prompt frequencies."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_lexicon_serve as original
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
SIZE = 81984
KEY = "ascii"
ROOT = original.lex.ROOT / "alphabet"
lex = isolated(original.lex)
lex.ROOT, lex.K, lex.SCRIPT, lex.USED = ROOT, SIZE, SCRIPT, KEY
lex.ARMS = (lex.BASE, lex.LOW, KEY)


def alphabet():
    return frozenset(map(chr, range(33, 127))) | frozenset(map(chr, range(256, 290)))


def select(tokens, rules, active, arm):
    if arm != KEY:
        return original.lex.select(tokens, rules, (), arm, limit=SIZE)
    allowed = alphabet()
    if (
        len(tokens) != lex.N
        or frozenset(x.decode() for x in tokens[lex.SPECIAL : lex.SPECIAL + 128])
        != allowed
    ):
        raise ValueError("Unexpected initial byte alphabet")
    ascii_ids = {i for i, w in enumerate(tokens) if set(w.decode()) <= allowed}
    keep = ascii_ids | set(range(lex.MANDATORY))
    if len(keep) != SIZE:
        raise ValueError("Unexpected vocabulary count")
    for x, y, z in rules:
        if (x in ascii_ids and y in ascii_ids) != (z in ascii_ids) or tokens[
            x
        ] + tokens[y] != tokens[z]:
            raise ValueError("Non-closed token alphabet")
    return tuple(sorted(keep))


def program(kind):
    old = original.u.lib.program(kind)
    if old.count("llama_vocab_n_tokens(v)==4096") != 1:
        raise ValueError("Changed token count check")
    return old.replace(
        "llama_vocab_n_tokens(v)==4096", f"llama_vocab_n_tokens(v)=={SIZE}"
    )


def sources():
    return [
        checksum(mod.SCRIPT)
        for mod in (original, original.u, original.u.lib, original.lex)
    ]


lex.select = select
lib = isolated(original.u.lib)
lib.lex, lib.SCRIPT = lex, SCRIPT
lib.backend.ROOT, lib.backend.SCRIPT, lib.backend.program = (
    ROOT / "native",
    SCRIPT,
    program,
)
lib.backend.native.cache_clear()
lib.native = lib.backend.native(lex.n.runner.TOOLS)

u = isolated(original.u)
u.SCRIPT, u.lex, u.lib, u.ROOT = SCRIPT, lex, lib, ROOT / "input-audit"
old_audit = u.config
u.config = lambda arm: {**old_audit(arm), "sources": sources()}

v = isolated(original)
v.u, v.lex, v.ROOT, v.SCRIPT = u, lex, ROOT / "deployment", SCRIPT
v.ORDER = (lex.BASE, KEY, lex.LOW, lex.BASE)
old_config = v.config
v.config = lambda device, d, i: {**old_config(device, d, i), "sources": sources()}


@cache
def check_ascii():
    full = u.checked(lex.BASE)[3]
    trial = u.checked(KEY)[3]
    for group in u.GROUPS:
        for key, old, now in zip(
            u.panels()[group], full[group], trial[group], strict=True
        ):
            data = key[1].encode() if group in u.TEXTS else bytes(u.n.prior.encode(key))
            if data.isascii() and old != now:
                raise ValueError("A fully ASCII prompt was resegmented")
    return True


def jobs():
    for job in v.jobs():
        yield replace(
            job, key=job.key.replace("portable-lexicon-", "portable-alphabet-")
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            lib.native.build()
            lib.native.built()
        elif len(sys.argv) == 2:
            u.run(sys.argv[1])
            if sys.argv[1] == KEY:
                check_ascii()
        elif len(sys.argv) == 3 and sys.argv[1] == v.CPU:
            check_ascii()
            for i in range(len(v.ORDER)):
                v.run(v.CPU, int(sys.argv[2]), i)
        elif len(sys.argv) == 4 and sys.argv[1] == v.GPU:
            check_ascii()
            v.run(v.GPU, int(sys.argv[2]), int(sys.argv[3]))
        else:
            raise ValueError("Unknown alphabet trial")
