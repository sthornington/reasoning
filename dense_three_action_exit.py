"""Capture the same terminal token at four depths of the physical 11-block student."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_action_repeat as previous
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
r, n, p, t, z = previous.r, previous.n, previous.p, previous.t, previous.z
q, h = r.q, previous.m.e.cap
ROOT = r.ROOT / "exits"
DEPTHS = (4, 7, 9, 11)
SITES = tuple(d - 1 for d in DEPTHS)
SEED = 2460102
TRAIN = p.TRAIN
DEV = p.TEST
TEST = r.TEST
ALL = (TRAIN, *DEV, *TEST)


@cache
def fresh():
    m = isolated(r)
    m.SEED = SEED
    m.ROOT = ROOT
    m.SCRIPT = SCRIPT
    old = m.validate

    @cache
    def check():
        key = old()
        if set(previous.requests()) & {x for s in TEST for x in m.requests(s)}:
            raise ValueError("Request reused from replication")
        return digest([key, r.validate(), checksum(r.SCRIPT), checksum(SCRIPT)])

    m.validate = check
    return m


def panel(s):
    if s not in ALL:
        raise ValueError("Unknown depth panel")
    return fresh().panel(s) if s in TEST else p.panel(s)


@cache
def requests(s):
    return p.all_requests(panel(s))


@cache
def validate():
    current = [k for s in ALL for k in requests(s)]
    if len(current) != 384 * len(ALL) or len(set(current)) != len(current):
        raise ValueError("Repeated depth probe")
    return digest([fresh().validate(), checksum(h.SCRIPT), checksum(z.SCRIPT), current])


def program(kind):
    code = h.program(kind)
    for before, after in [
        ("llama_model_n_layer(model) == 15", "llama_model_n_layer(model) == 11"),
        ("probe.count==15", "probe.count==11"),
        (
            "for(int site:{10,13,14})",
            "for(int site:{" + ",".join(map(str, SITES)) + "})",
        ),
        (
            'const bool capture=mode=="capture";',
            'const bool capture=mode=="capture"; check(capture, "Trace only");',
        ),
    ]:
        if code.count(before) != 1:
            raise ValueError("Unexpected capture code")
        code = code.replace(before, after)
    return code


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)


@cache
def source():
    m = isolated(h)
    m.ROOT = ROOT / "cpu"
    m.SCRIPT, m.SITES, m.STORAGE, m.native = SCRIPT, SITES, n.D * 4 * len(SITES), native
    m.panel = SimpleNamespace(
        SCRIPT=SCRIPT, ALL=ALL, requests=requests, validate=validate, p=p
    )
    old = m.spec
    m.spec = lambda s: {**old(s), "export": t.checked(t.CPU)[z.EDGE][0]}
    return m


def marker(s):
    return source().marker(s)


@cache
def checked(s):
    m = source()
    path, sec, rss = m.checked(s)
    ids = n.check_rows(marker(s), m.STORAGE, len(requests(s)))[0]
    if s in DEV or s == TRAIN:
        old = previous.fit.data.source() if s == TRAIN else h
        old.checked(s)
        if ids != n.check_rows(old.marker(s), old.STORAGE, 384)[0]:
            raise ValueError("Changed token sequence across depths")
    return path, sec, rss


def states(s, d):
    import numpy as np

    buf = np.memmap(checked(s)[0], mode="r", dtype="<f4", shape=(384, len(SITES), n.D))
    return previous.fit.f.normalize(buf[:, DEPTHS.index(d)])


def run(s):
    validate()
    m = source()
    if not m.marker(s).exists():
        # The parent validators also inspect the other student. Resolve them
        # before entering the single-export context.
        expected = m.spec(s)["export"]
        m.ROOT.mkdir(exist_ok=True, parents=True)
        with (
            z.export.engine().active(h.MODEL) as files,
            z.opened(files, z.EDGE) as (cut, info),
        ):
            if info != expected:
                raise ValueError("Different 11-block export")
            m.capture(s, cut)
    checked(s)


def jobs():
    from campaign import Work

    base = z.job()
    yield replace(
        base,
        key="portable-exit-build",
        marker=native.BUILD,
        command=(*base.command[:-1], SCRIPT.name, "build"),
        requires=(h.native.BUILD, t.marker(t.CPU), previous.marker(previous.fit.RESET)),
    )
    last = native.BUILD
    for s in ALL:
        yield Work(
            "portable-exit-capture-" + s,
            marker(s),
            ("flock", ".local/exit-capture.lock", "python3", "-Bu", SCRIPT.name, s),
            (last,),
        )
        last = marker(s)
    teacher = p.job()
    yield replace(
        teacher,
        key="portable-exit-teacher",
        marker=fresh().reference(TEST[-1]).marker(p.ref.LONG),
        command=(*teacher.command[:-2], SCRIPT.name, "teacher"),
        requires=(previous.r.reference(TEST[-1]).marker(p.ref.LONG), native.BUILD),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            validate()
            native.build()
            native.built()
        elif sys.argv[1:] == ["teacher"]:
            validate()
            model = p.ref.teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
            for mode in p.ref.MODES:
                for s in TEST:
                    ref = fresh().reference(s)
                    ref.ROOT.mkdir(parents=True, exist_ok=True)
                    ref.run(mode, model)
        else:
            run(*sys.argv[1:])
