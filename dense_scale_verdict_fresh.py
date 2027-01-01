"""Fresh 120B comparison with an autonomous reread at three deployment sizes."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_verdict_fit as fit
import dense_scale_verdict_live as live
from binding_portable import checksum
from width_study import read

w, c, d, j = fit.w, fit.c, fit.d, fit.j
t = w.t
SCRIPT = Path(__file__)
ROOT = fit.v.ROOT / "fresh"
SEAL = ROOT / "seed.json"
SMALL = "joint14"
ARMS = (t.REF, c.BASE, w.COPY, fit.TEACH, SMALL, c.RESET)
REVIEW = "review"
isolate = j.d.previous.isolate


def deployment(m):
    if m == SMALL:
        return d.tr.deployment(m)
    if m == fit.TEACH:
        return fit.deployment(m)
    if m not in ARMS:
        raise ValueError("Unknown size")
    return w.fresh.deployment(m)


def generate(seed):
    return {
        t.s.TEST: [
            q._replace(uid="review-" + q.uid, group="review-" + q.group)
            for q in t.generate(seed)[t.s.TEST]
        ]
    }


def spec():
    return {
        **t.spec(),
        "generator": checksum(t.SCRIPT),
        "driver_review": checksum(SCRIPT),
        "rule": checksum(live.SCRIPT),
        "work": checksum(w.SCRIPT),
        "frozen": [
            read(k)["digest"]
            for k in (fit.READY, w.fresh.SEAL, live.n.v.suffix.marker(c.RESET))
        ],
        "deployments": {m: deployment(m)[1] for m in ARMS},
    }


@cache
def study():
    obj = isolate(t)
    obj.SCRIPT, obj.ROOT, obj.SEAL = SCRIPT, ROOT, SEAL
    obj.ARMS = ARMS
    obj.spec, obj.generate, obj.deployment = spec, generate, deployment
    return obj


def unique(data):
    old = {q.prompt for part in t.s.study().values() for q in part}
    for panel in (
        t.d.t.rep.x.panel().study()[t.s.TEST],
        t.panel().study()[t.s.TEST],
        t.generate(w.fresh.prev.next_step.SEED)[t.s.TEST],
        w.fresh.prev.distinct(),
        w.fresh.distinct(),
    ):
        old.update(q.prompt for q in panel)
    if (
        len(data) != t.N
        or len({q.prompt for q in data}) != t.N
        or len(d.p.groups(data)) != 96
        or any(q.prompt in old for q in data)
    ):
        raise ValueError("Overlap with an earlier question or missing prompt")
    return data


@cache
def questions():
    return unique(study().panel().study()[t.s.TEST])


def seal():
    for m in ARMS[:-1]:
        _, ref, paths = deployment(m)
        d.tr.r.t.a.verify(ref, paths)
    study().panel().freeze()
    questions()


@cache
def joined():
    return questions(), study().student().checked(t.REF, t.DIRECT)["ids"][t.s.TEST]


runner = isolate(w)
review = isolate(live)
runner.ROOT = ROOT / "review"
runner.SCRIPT = SCRIPT
runner.STEPS = tuple((w.WRITE, m) for m in ARMS)
runner.joined = joined
runner.deployment = deployment
review.runner = runner
review.setup = runner.config
review.w = isolate(w)
review.w.ZERO = c.BASE


def checked(task, m, file=None):
    return review.checked(task, m, file)


runner.config, runner.write_work, runner.checked = (
    review.config,
    review.generate,
    checked,
)


def jobs():
    from campaign import Work

    deps = [fit.READY, w.fresh.SEAL, live.n.v.suffix.marker(c.RESET)]
    yield Work(
        "review-fresh-seal", SEAL, ("python3", "-B", SCRIPT.name, "seal"), tuple(deps)
    )
    deps.append(SEAL)
    z = study()
    args = (*j.c.d.job().command[:-2], SCRIPT.name)
    path = z.student().marker(t.REF, t.DIRECT)
    yield Work("review-fresh-tokenize", path, (*args, t.DIRECT, t.REF), tuple(deps))
    deps.append(path)
    path = z.teacher().marker(t.s.TEST)
    yield Work(
        "review-fresh-teacher",
        path,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, t.TEACHER),
        tuple(deps),
    )
    deps.append(path)
    for m in ARMS:
        for mode in (t.LONG, REVIEW):
            path = (
                z.student().marker(m, mode)
                if mode == t.LONG
                else runner.marker(w.WRITE, m)
            )
            yield Work(
                "review-fresh-" + mode + "-" + m, path, (*args, mode, m), tuple(deps)
            )
            deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode = sys.argv[1]
        if mode == "seal":
            seal()
        else:
            questions()
            if mode == t.TEACHER:
                study().teacher().run()
            elif mode == REVIEW:
                runner.run(w.WRITE, sys.argv[2])
            elif mode in (t.DIRECT, t.LONG):
                study().student().run(sys.argv[2], mode)
            else:
                raise ValueError("Unknown reader mode")
