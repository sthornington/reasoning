"""Repeat the complete incoming token stream, selecting first-pass or second-pass keys."""

from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_attend as attention
import dense_three_receipts_balance_trial as b
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
f, k, n, t = b.fit.f, attention.k, b.n, b.t
ROOT = b.p.ROOT / "twice"
DONE = ROOT / "conditions" / "verified.json"
ONE = b.fit.KEEP
FIRST, LAST, PLAIN_FIRST, PLAIN_LAST = ("oldkeys", "newkeys", "oldplain", "newplain")
ARMS = (ONE, FIRST, LAST, b.LATE, PLAIN_FIRST, PLAIN_LAST)
FLAGS = {ONE: 0, FIRST: 3, LAST: 4, b.LATE: 0, PLAIN_FIRST: 3, PLAIN_LAST: 4}
SIZE, COUNT = f.SIZE, f.COUNT


def program(kind):
    return k.patch(
        attention.program(kind),
        [
            ("control>=0 && control<=2", "(control==0 || control==3 || control==4)"),
            (
                "auto ids=unpack(); if(probe.layer>=0)probe.begin(ids);",
                r"""
        auto ids=unpack();
        check(probe.layer==9,"Expected trained late attention");
        probe.begin(ids);
        if(probe.control>=3) {
            const Request original=ids;
            ids.insert(ids.end(),original.begin(),original.end());
            check(ids.size()+24<=512 && ids.size()==2*original.size() &&
                  std::equal(ids.begin(),ids.begin()+original.size(),ids.begin()+original.size()),
                  "Unexpected replay");
        }
        """,
            ),
            (
                "n==int64_t(embeddings.size()-1)*width",
                "n==int64_t(embeddings.size()-1)*width*(control>=3?2:1)",
            ),
            (
                "ggml_backend_tensor_get(t,prompt.data(),0,n*sizeof(float));",
                r"""
        const size_t bytes=prompt.size()*sizeof(State);
        ggml_backend_tensor_get(t,prompt.data(),control==4?bytes:0,bytes);
        """,
            ),
        ],
    )


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)


def parent(a):
    if a not in ARMS:
        raise ValueError("Unknown repeat test")
    return b.LATE if a in (b.LATE, PLAIN_FIRST, PLAIN_LAST) else ONE


def head(a):
    if a == t.RESTORE:
        a = ONE
    if a not in ARMS:
        raise ValueError("Wrong replay")
    return DONE.with_name(a + ".attention")


def payload(a):
    source = b.head(parent(a)).read_bytes()
    fields = f.HEADER.unpack_from(source)
    if fields != f.flags(f.LATE) or len(source) != SIZE:
        raise ValueError("Wrong attention file")
    return f.HEADER.pack(*fields[:3], FLAGS[a]) + source[f.HEADER.size :]


def config():
    b.fit.checked()
    return {
        "script": checksum(SCRIPT),
        "native": native.built(),
        "decoder": checksum(attention.SCRIPT),
        "fit": read(b.fit.DONE)["digest"],
        "flags": FLAGS,
    }


@cache
def checked(file=DONE):
    hashes = n.STORE.load(file, config())
    for a in ARMS:
        if checksum(head(a)) != hashes[a] or head(a).read_bytes() != payload(a):
            raise ValueError("Replay changed learned parameters")
    return hashes


def build():
    native.build()
    if DONE.exists():
        return checked()
    cfg = config()
    DONE.parent.mkdir(exist_ok=True, parents=True)
    for a in ARMS:
        head(a).write_bytes(payload(a))
    n.STORE.save(DONE, cfg, {a: checksum(head(a)) for a in ARMS}, checked)


def job():
    base = attention.job()
    return replace(
        base,
        key="receipts-open-replay-build",
        marker=DONE,
        command=(*base.command[:-1], SCRIPT.name),
        requires=(b.fit.DONE, attention.native.BUILD),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
