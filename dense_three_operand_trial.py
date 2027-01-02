"""Independently reopen the compact body and edited action rows for each GPU test."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_operand_eval as e
import dense_three_operand_resume as resume
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
f, c, n, p, panel = e.f, e.c, e.n, e.p, e.panel
MODEL = f.MODEL
ROOT = f.ROOT / "native"


@cache
def stage():
    m = isolated(c.orig)
    m.ROOT = ROOT
    m.fit = SimpleNamespace(ARMS=f.ARMS, head=lambda model, a: f.head(a))
    return m


def marker(a):
    return stage().marker(MODEL, a)


def prompts():
    return [r for s in e.NUMERIC for r in panel.requests(s)]


def spec(a):
    f.checked()
    for s in e.TEST:
        e.checked(s)
    return {
        "script": checksum(SCRIPT),
        "actions": checksum(c.orig.SCRIPT),
        "native": n.native.built(),
        "replay": [read(e.marker(s))["digest"] for s in e.TEST],
        "test": panel.validate(),
        "body": n.z.export.engine().deployment(MODEL)[1],
        "arm": a,
        "projection": checksum(f.head(a)),
    }


def numeric(a):
    dest = marker(a)
    size = len(prompts())
    ids, secs, rss = n.check_rows(dest, n.FLOATS.size, size)
    previous = [
        r
        for s in e.NUMERIC
        for r in n.check_rows(e.cap.marker(s), e.cap.STORAGE, len(panel.requests(s)))[0]
    ]
    if ids != previous:
        raise ValueError("Unmatched arithmetic requests")
    b = dest.with_suffix(".bin").read_bytes()[: size * n.FLOATS.size]
    if (
        a == f.RESTORE
        and b != marker(f.BASE).with_suffix(".bin").read_bytes()[: len(b)]
    ):
        raise ValueError("Arithmetic rollback failed")
    cut = len(panel.requests(panel.HELD)) * n.FLOATS.size
    return (
        {
            s: e.answers(s, raw)
            for s, raw in zip(e.NUMERIC, (b[:cut], b[cut:]), strict=True)
        },
        secs,
        rss,
    )


@cache
def checked(a, file=None):
    doc = n.STORE.load(file or marker(a), spec(a))
    if doc["numeric"] != n.hashes(marker(a)):
        raise ValueError("Changed arithmetic output")
    results, secs, rss = numeric(a)
    for s in p.TEST:
        hashes, values = stage().episode(MODEL, a, s)
        if doc[s] != hashes:
            raise ValueError("Changed interaction")
        earlier = c.study().checked(MODEL, c.DEEP)[s]
        if values[3][:288] != earlier[3][:288]:
            raise ValueError("Unmatched interaction requests")
        if a in (f.BASE, f.RESTORE):
            old, _ = c.study().episode(MODEL, c.DEEP, s)
            if values[:4] != earlier[:4] or any(
                x[-1] != y[-1] for x, y in zip(hashes, old, strict=True)
            ):
                raise ValueError("Original behavior did not restore")
        results[s] = values
    return results, secs, rss


def run(a):
    dest = marker(a)
    if dest.is_file():
        return checked(a)
    cfg = spec(a)
    with n.z.export.engine().active(MODEL) as files:
        n.collect(dest, files, prompts(), f.head(a))
        data = {"numeric": n.hashes(dest)}
        for s in p.TEST:
            data[s] = stage().episode(MODEL, a, s, files)[0]
    n.STORE.save(dest, cfg, data, lambda tmp: checked(a, tmp))
    print("Verified independent model decisions", a, flush=True)


@cache
def reference():
    m = isolated(p.ref)
    m.ROOT = ROOT / "reference"
    m.panel = SimpleNamespace(
        SCRIPT=SCRIPT,
        panel=prompts,
        first=lambda x: x,
        advance=lambda x, a: [],
        score=panel.tiles.teacher_score,
    )
    base = m.config

    def config(mode):
        return {
            **base(mode),
            "questions": digest(prompts()),
            "scoring": checksum(panel.tiles.SCRIPT),
        }

    m.config = config
    return m


def teacher_job():
    prev = p.job()
    return replace(
        prev,
        key="operand-change-teacher",
        marker=reference().marker(p.ref.LONG),
        command=(*prev.command[:-2], SCRIPT.name, "teacher"),
        requires=(marker(f.RESTORE), prev.marker),
    )


def jobs():
    yield from resume.jobs()
    yield f.job()
    yield e.job()
    prev = e.job().marker
    start = n.z.trial.prior.job()
    for a in f.ARMS:
        yield replace(
            start,
            key="operand-change-" + a,
            marker=marker(a),
            command=(*start.command[:-2], SCRIPT.name, a),
            requires=(prev,),
        )
        prev = marker(a)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["teacher"]:
            m = reference()
            m.ROOT.mkdir(exist_ok=True, parents=True)
            teacher = m.teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
            for mode in m.MODES:
                m.run(mode, teacher)
        else:
            run(*sys.argv[1:])
