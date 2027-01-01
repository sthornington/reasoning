"""Test fixed layers and training choices on two additional teacher draws."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_verdict_fresh as v
import dense_three_factor as m
from binding_portable import checksum
from skills_probe import digest
from width_study import read

tr, j = m.tr, m.tr.j
SCRIPT = Path(__file__)
ROOT = tr.ROOT / "separate"
DONE = ROOT / "scores.json"
LAYERS = (13, 17)
DRAWS = {"factor": v.w.fresh, "review": v}
TOTAL = 768


@cache
def inputs():
    seen = {q.prompt for k in tr.PANEL for q in tr.questions(k)}
    ids = {tuple(r) for part in tr.inputs().values() for r in part}
    result = {}
    for label, draw in DRAWS.items():
        study = draw.study()
        qs = study.panel().study()[tr.s.TEST]
        rows = study.student().inputs()[tr.s.TEST]
        if (
            len(qs) != 384
            or len(rows) != 384
            or list(study.teacher().s.study()[tr.s.TEST]) != list(qs)
        ):
            raise ValueError("Mismatched teacher and student")
        for q, x in zip(qs, rows, strict=True):
            if q.prompt in seen or tuple(x) in ids or len(x) > 512:
                raise ValueError("Duplicate prompt or invalid prefix")
            seen.add(q.prompt)
            ids.add(tuple(x))
        result[label] = rows
    return result


def config(name):
    return {
        "driver": checksum(SCRIPT),
        "reader": checksum(Path(m.__file__)),
        "weights": tr.deployment(name)[1],
        "training": read(tr.stage().marker(name))["digest"],
        "data": digest(inputs()),
        "teacher": [
            read(k.study().teacher().marker(tr.s.TEST))["digest"]
            for k in DRAWS.values()
        ],
        "engine": tr.c.trace.built(),
        "capture": checksum(tr.r.SCRIPT),
    }


@cache
def stage():
    z = j.d.previous.isolate(tr.r)
    z.ORDER = (m.MODEL,)
    z.SPLITS = tuple(DRAWS)
    z.ROOT, z.TOTAL = ROOT, TOTAL
    z.REPEATS = tuple(range(0, TOTAL, 32))
    z.config, z.deployment = config, tr.deployment
    z.origin = SimpleNamespace(inputs=inputs)
    return z


def spec():
    return {
        "model": config(m.MODEL),
        "trace": read(stage().marker(m.MODEL))["digest"],
        "teacher": read(m.product.f.teacher.marker(tr.s.TRAIN))["digest"],
        "analysis": [
            checksum(Path(z.__file__))
            for z in (m.reader, m.product, m.capture, m.grouped)
        ],
    }


def checked(file=DONE):
    doc = j.c.load(file, spec())
    if set(doc) != set(DRAWS):
        raise ValueError("Incomplete draws")
    for label in DRAWS:
        if set(doc[label]) != set(map(str, LAYERS)):
            raise ValueError("Incomplete layers")
        for scores in doc[label].values():
            if set(scores["shared_with_teacher"]) != set(m.METHODS):
                raise ValueError("Missing controls")
            for unit in m.UNITS:
                retained = scores["shared_with_teacher"]
                diff = scores["three_vs_two_on_teacher_successes"][unit]
                if (
                    any(
                        not 0 <= a[unit] <= scores["teacher"][unit]
                        for a in retained.values()
                    )
                    or retained["three"][unit] - retained["two"][unit]
                    != diff["gained"] - diff["lost"]
                ):
                    raise ValueError("Invalid changes")
    return doc


def evaluate():
    import numpy as np

    if DONE.is_file():
        return checked()
    cfg = spec()
    train = tr.questions("train")
    rows = m.product.f.teacher.checked(tr.s.TRAIN)["rows"]
    if len(train) != 288 or any(
        m.response(q, x[1]) != m.response(q, q.answer)
        for q, x in zip(train, rows, strict=True)
    ):
        raise ValueError("Training target mismatch")
    states = m.capture.states(m.MODEL)[0][: len(train)]
    y = m.targets(train, rows)
    cv = m.training_scan(states, train, y)
    if any(m.select(cv, k) != 17 for k in ("two", "three")):
        raise ValueError("Training selection changed")
    weights = {l: m.reader.readout(states[:, 2 * l], y) for l in LAYERS}
    z = stage()
    doc = z.checked(m.MODEL, verify=True)
    size = tr.f.W * m.capture.SITES + m.capture.OUTPUTS
    raw = np.memmap(
        z.marker(m.MODEL).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(TOTAL + len(z.REPEATS), size),
    )[:TOTAL]
    if (
        not np.array_equal(raw[:, -m.capture.OUTPUTS :], doc["rows"])
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Changed capture")
    data = raw[:, : -m.capture.OUTPUTS].reshape(TOTAL, m.capture.SITES, tr.f.W)
    result = {}
    for i, (label, draw) in enumerate(DRAWS.items()):
        teacher = draw.study().teacher()
        qs = teacher.s.study()[tr.s.TEST]
        rows = teacher.checked(tr.s.TEST)["rows"]
        result[label] = {
            str(l): m.evaluate(
                qs,
                rows,
                m.reader.normalize(data[i * 384 : (i + 1) * 384, 2 * l]) @ weights[l],
            )
            for l in LAYERS
        }
    j.c.save(DONE, cfg, result, checked)
    print("Verified fixed readers and teacher overlap", len(result), flush=True)


def jobs():
    from campaign import Work

    dest = stage().marker(m.MODEL)
    yield Work(
        "three-factor-draws",
        dest,
        (*j.c.d.job().command[:-2], SCRIPT.name, "trace"),
        (
            tr.stage().marker(m.MODEL),
            *(d.study().teacher().marker(tr.s.TEST) for d in DRAWS.values()),
        ),
    )
    yield Work(
        "three-factor-readers",
        DONE,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-factor"),
        (dest,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["trace"]:
            stage().run(m.MODEL)
        else:
            evaluate()
