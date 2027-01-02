"""Reload the comparison edits for held decisions, autonomous searches and logic."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_unit_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from width_study import read

SCRIPT = Path(__file__)
cap, C, ORDER = fit.cap, fit.C, fit.ORDER
prior = cap.z
TOOLS, LOGIC = PANELS = prior.PANELS
ROOT = fit.ROOT / "native"
READY = ROOT / "new-questions.json"
native = cap.RUNNER.native(cap.RUNNER.TOOLS)
study = isolated(prior)
study.h = SimpleNamespace(s=prior.h.s, A=prior.fit.RECEIPT)
study.fit, study.prior, study.SCRIPT = fit, prior, SCRIPT
study.ORDER = ORDER
stage = study.stage
stage.SCRIPT, stage.ROOT, stage.w = SCRIPT, ROOT, fit
stage.PRIMARY, stage.CHECKS = ORDER, ORDER
marker, checked = study.marker, study.checked


def config():
    fit.checked()
    cap.checked()
    return {
        "script": checksum(SCRIPT),
        "loader": checksum(prior.SCRIPT),
        "weights": read(fit.READY)["digest"],
        "model": prior.h.s.w.fit.cap.runner().deployment(C)[1],
        "native": native.built(),
        "source": read(cap.READY)["digest"],
        "questions": checksum(cap.panel.SCRIPT),
    }


def path(a):
    if a not in ORDER:
        raise ValueError("Unexpected comparison")
    return ROOT / ("held-" + a + ".bin")


def hashes(a):
    return [checksum(p) for p in (path(a), path(a).with_suffix(".ids"))]


def parse(a):
    n = cap.panel.TEST
    ids, raw, sec, rss = stage.stage(TOOLS).collect(path(a), n)
    seqs = cap.RAW.with_suffix(".ids").read_text().splitlines()[cap.TRAIN : cap.N]
    if ids != [list(map(int, s.split())) for s in seqs]:
        raise ValueError("New prompt tokens disagree with capture")
    return raw, sec, rss


@cache
def held(file=None):
    doc = cap.STORE.load(file or READY, config())
    if set(doc) != set(ORDER):
        raise ValueError("Missing generated condition")
    out = {}
    for a in ORDER:
        if doc[a] != hashes(a):
            raise ValueError("Changed held generation")
        out[a] = parse(a)
    if out[fit.RESET][0] != out[fit.BASE][0]:
        raise ValueError("Unstable held generation rollback")
    return out


def run():
    if READY.is_file():
        return held()
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    seq = [r[0] for r in cap.cases()[cap.TRAIN :]]
    seq += [seq[i] for i in stage.stage(TOOLS).b.d.source.repeats(cap.panel.TEST)]
    engine = prior.h.s.w.fit.cap.runner()
    doc = {}
    with engine.active(C):
        n, ref, files, _ = engine.deployment(C)
        verify = prior.h.s.old.t.t.c.tr.r.t.a.verify
        for a in ORDER:
            verify(ref, files)
            prepare_student([SCRIPT.name])
            dest = path(a)
            tmp, _ = prior.h.s.old.t.t.execute(
                n, files, seq, native.EXE, dest, fit.head(C, a)
            )
            verify(ref, files)
            Path(str(tmp) + ".ids").replace(dest.with_suffix(".ids"))
            tmp.replace(dest)
            parse(a)
            doc[a] = hashes(a)
            print("Verified complete held replies", a, flush=True)
    cap.STORE.save(READY, cfg, doc, lambda file: held(file))


def held_job():
    from campaign import Work

    driver = next(prior.jobs(TOOLS)).command[:-3]
    return Work(
        "comparison-unit-held",
        READY,
        (*driver, SCRIPT.name, "held"),
        (native.BUILD, fit.READY, cap.READY),
    )


def jobs(p):
    for job in study.jobs(p):
        yield replace(job, key=job.key.replace("catalog-contact-", "comparison-unit-"))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "held":
            run()
        else:
            study.run(*sys.argv[1:])
