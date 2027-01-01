"""Refit only the comparison direction and test it on assisted and independent histories."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_answer_layout as layout
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = layout.ROOT / "direction"
f, diag = layout.old, layout.correct
BASE, FIT, NEG, RESET = ORDER = ("names", "direction", "reverse", "rollback")
ROW = layout.span_row(23)
ALPHA = 0.001


def marker(c):
    if c not in f.cap.CUTS:
        raise ValueError("Unknown physical file")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown comparison")
    if a in (BASE, RESET):
        return layout.head(c, layout.BOTH)
    return ROOT / (c + "-" + a + ".head")


def targets():
    qs = list(f.source.c.s.panel())
    y = [1 if q["above"] else -1 for q in qs]
    if len(y) != 768 or any(sum(y[i : i + 32]) for i in range(0, len(y), 32)):
        raise ValueError("Unbalanced comparison conditions")
    return y


def config(c):
    layout.checked(c)
    return {
        "script": checksum(SCRIPT),
        "layout": read(layout.marker(c))["digest"],
        "initial": checksum(head(c, BASE)),
        "capture": read(f.capture.marker(c))["digest"],
        "method": checksum(f.source.SCRIPT),
        "directions": digest(targets()),
        "ridge": ALPHA,
    }


def install(parent, weights):
    values = layout.WEIGHTS.unpack(weights)
    if (
        len(parent) != f.LENGTH + 8 + 9 * 4 * f.source.W
        or not all(map(math.isfinite, values))
        or not any(values)
        or weights == parent[ROW]
    ):
        raise ValueError("Wrong comparison row")
    minus = layout.WEIGHTS.pack(*(-v for v in values))
    return {
        a: parent[: ROW.start] + v + parent[ROW.stop :]
        for a, v in ((FIT, weights), (NEG, minus))
    }


def checked(c, file=None):
    doc = f.STORE.load(file or marker(c), config(c))
    proposed = install(head(c, BASE).read_bytes(), head(c, FIT).read_bytes()[ROW])
    for a, v in proposed.items():
        if head(c, a).read_bytes() != v or checksum(head(c, a)) != doc["files"][a]:
            raise ValueError("Unexpected change outside row 23")
    if (
        set(doc["held"]) != set(ORDER[:-1])
        or any(not 0 <= v <= 384 for v in doc["held"].values())
        or not 0 <= doc["gap"] < 1e-6
    ):
        raise ValueError("Invalid projection audit")
    return doc


def learn(x, y):
    import numpy as np

    if len(x) != 768 or len(y) != 768:
        raise ValueError("Missing command openings")
    # First twelve subjects only. All remaining subjects stay out of the solve.
    return f.source.projection(x[:384], np.asarray(y[:384], dtype=float), ALPHA).astype(
        "<f4"
    )


def fit(c):
    import numpy as np

    cfg = config(c)
    data = f.capture.checked(c)
    x = np.fromfile(data, dtype="<f4", count=f.capture.N * f.source.D).reshape(
        f.capture.N, -1
    )
    x = f.source.f.gate.normalize(x.astype(float))
    y = np.array(targets())
    ROOT.mkdir(exist_ok=True, parents=True)
    proposed = install(head(c, BASE).read_bytes(), learn(x[:768], y).tobytes())
    files = {}
    for a, raw in proposed.items():
        head(c, a).write_bytes(raw)
        files[a] = checksum(head(c, a))
    held = {}
    for a in ORDER[:-1]:
        weight = np.frombuffer(head(c, a).read_bytes()[ROW], dtype="<f4")
        held[a] = int(((x[384:768] @ weight > 0) == (y[384:] > 0)).sum())
    # Independently validate the earlier closed-form separator correction.
    labels, train = f.labels()
    corrected = np.where(np.isin(labels, layout.NAMES), layout.SPACE, labels)
    if ((labels != corrected) & train).sum() != 96 or (
        (labels != corrected) & ~train
    ).sum() != 48:
        raise ValueError("Wrong obsolete label counts")
    merged = layout.head(c, layout.MERGE).read_bytes()
    direct, _ = f.learn(x, corrected, train)
    saved = np.frombuffer(
        merged, dtype="<f4", count=23 * f.source.D, offset=f.OFFSET
    ).reshape(23, -1)
    gap = float(np.max(np.abs(direct - saved)))
    steps = [
        f.measure(x, corrected, train, layout.head(c, a).read_bytes())[4]
        for a in (layout.BASE, layout.MERGE, layout.BOTH)
    ]
    f.STORE.save(
        marker(c),
        cfg,
        {"files": files, "held": held, "gap": gap, "steps": steps},
        lambda p: checked(c, p),
    )
    print(
        "Direction accuracy on 384 held openings",
        c,
        held,
        "separator checks",
        steps,
        gap,
        flush=True,
    )


def assisted(c):
    return marker(c).parent / c / "assisted.json"


def batch(c, a):
    return assisted(c).parent / (a + ".bin")


def probe_config(c):
    checked(c)
    return {
        "script": checksum(SCRIPT),
        "fit": read(marker(c))["digest"],
        "runner": diag.native.built(),
        "questions": digest(diag.cases(c)[:2]),
        "prior": read(diag.marker(c))["digest"],
    }


def invariant(event):
    # Vocabulary winner, operation, all four pointers and detector must stay fixed.
    return (event[0], *event[6:11], event[12])


def probe_check(c, file=None):
    doc = f.STORE.load(file or assisted(c), probe_config(c))
    result = {}
    for a in ORDER:
        path = batch(c, a)
        if doc[a] != diag.hashes(path):
            raise ValueError("Changed measurement")
        record = diag.parse(path, diag.BOTH, layout.trial.engine.stage(c))
        if a != BASE:
            original = result[BASE]
            if record[0] != original[0] or any(
                invariant(t[0]) != invariant(u[0])
                for t, u in zip(record[2], original[2], strict=True)
            ):
                raise ValueError(
                    "Comparison changed initial pointers or unrelated scores"
                )
            if a == NEG and any(
                t[0][13] != -u[0][13]
                for t, u in zip(record[2], result[FIT][2], strict=True)
            ):
                raise ValueError("Broken sign control")
            if a == RESET and record[:3] != original[:3]:
                raise ValueError("Non-reversible comparison")
        result[a] = record
    return result


def probe(c):
    cfg = probe_config(c)
    assisted(c).parent.mkdir(parents=True, exist_ok=True)
    seq = diag.cases(c)[0]
    z = layout.trial.engine.stage(c)
    rows = [[diag.ORDER.index(diag.BOTH), *v] for v in seq]
    rows.extend(rows[i] for i in z.b.d.source.repeats(diag.N))
    doc = {}
    with layout.trial.logic.physical.engine().active(c):
        n, ref, files, _ = layout.trial.logic.physical.engine().deployment(c)
        verify = diag.t.t.c.tr.r.t.a.verify
        for a in ORDER:
            path = batch(c, a)
            verify(ref, files)
            prepare_student([SCRIPT.name])
            tmp, _ = diag.t.t.execute(n, files, rows, diag.native.EXE, path, head(c, a))
            verify(ref, files)
            for suffix in (".ids", ".events"):
                Path(str(tmp) + suffix).replace(path.with_suffix(suffix))
            tmp.replace(path)
            diag.parse(path, diag.BOTH, z)
            doc[a] = diag.hashes(path)
            print("Compared directions on supplied histories", a, flush=True)
    f.STORE.save(assisted(c), cfg, doc, lambda file: probe_check(c, file))


model = SimpleNamespace(
    cap=f.cap,
    head=head,
    marker=marker,
    ORDER=ORDER,
    BASE=BASE,
    RESET=RESET,
    BOTH=FIT,
    EDITS=(FIT, NEG),
    checked=checked,
    old=SimpleNamespace(ROUTE=layout.BOTH),
)
sessions = isolated(layout.trial)
sessions.SCRIPT, sessions.fit, sessions.parent = SCRIPT, model, layout.sessions.engine
(
    sessions.engine.SCRIPT,
    sessions.engine.ROOT,
    sessions.engine.fit,
    sessions.engine.ORDER,
) = SCRIPT, ROOT / "sessions", model, ORDER
sessions.test.SCRIPT, sessions.test.ROOT, sessions.test.fit = (
    SCRIPT,
    ROOT / "controls",
    model,
)
sessions.COMPARE = (BASE, FIT, RESET)


def verify_logic(c, p):
    checked(c)
    z = sessions.test.stage(c, p)
    before = z.checked(p, BASE)[:2]
    if (
        before != layout.sessions.test.stage(c, p).checked(p, layout.BOTH)[:2]
        or before != z.checked(p, RESET)[:2]
        or before[1] != z.checked(p, FIT)[1]
    ):
        raise ValueError("Control drift")


sessions.verify_logic = verify_logic


def jobs(c):
    from campaign import Work

    driver = f.cap.twin.job(f.cap.twin.CUTS[0]).command[:-2]
    yield Work(
        "direction-row-" + c,
        marker(c),
        (
            "flock",
            ".local/readapt.lock",
            "./run-block-cut",
            "--direction-row",
            c,
            "fit",
        ),
        (layout.marker(c),),
    )
    yield Work(
        "direction-replay-" + c,
        assisted(c),
        (*driver, SCRIPT.name, c, "probe"),
        (marker(c), diag.marker(c)),
    )
    deps = [marker(c), layout.sessions.engine.marker(c), assisted(c)]
    for a in ORDER:
        path = sessions.engine.stage(c).marker(a)
        yield Work(
            "direction-session-" + c + "-" + a,
            path,
            (*driver, SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(path)
    for p in (layout.trial.REPLAY, *layout.trial.logic.prior.PANELS):
        path = sessions.test.marker(c, p)
        yield Work(
            "direction-guard-" + c + "-" + p,
            path,
            (*driver, SCRIPT.name, c, p),
            (*deps, layout.sessions.test.marker(c, p)),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, key = sys.argv[1:]
        if key == "fit":
            fit(c)
        elif key == "probe":
            probe(c)
        elif key in layout.trial.logic.PANELS:
            sessions.independent(c, key)
        else:
            sessions.run(c, key)
