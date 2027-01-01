"""Install a smaller pair of evidence weights and verify a shared continuation."""

import array
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_evidence_axes as axes
import dense_three_evidence_runner as runner
import dense_three_order_distill as order
import dense_three_time_trial as time
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = axes.ROOT / "deployed"
BASE, FLOOR, FIRST, LABEL, TEACHER, ROTATED, CARD, DATE, RESET = ORDER = (
    "omit",
    "floor",
    "three",
    *axes.METHODS,
    "negate-card",
    "negate-date",
    "rollback",
)
EDITS = ORDER[1:-1]
SLICE = time.ROWS
POLICY = time.POLICY
WIDTH = axes.depth.D
SITES = [11, 13]
PANEL = order.PANEL


def marker(c):
    if c not in axes.CUTS:
        raise ValueError("Unknown model")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown treatment")
    if a in (BASE, RESET):
        return time.head(c, time.MASK)
    return ROOT / (c + "-" + a + ".head")


def install(parent, weights, sites):
    if (
        len(parent) != time.f.LENGTH + 8 + 9 * 4 * WIDTH
        or struct.unpack_from("<i", parent, POLICY) != (6,)
        or sites != SITES
        or set(weights) != set(axes.METHODS)
        or any(len(w) != 2 * (WIDTH + 1) * 4 for w in weights.values())
    ):
        raise ValueError("Unexpected baseline, site or factor count")

    def code(m):
        return parent[:POLICY] + struct.pack("<i", m) + parent[POLICY + 4 :]

    result = {FLOOR: code(8), FIRST: code(9)}
    raw = code(7)
    body = raw[: SLICE.start] + raw[SLICE.stop :] + struct.pack("<2i", *sites)
    for m in axes.METHODS:
        result[m] = body + weights[m]
    for k, a in enumerate((CARD, DATE)):
        rows = array.array("f", weights[LABEL])
        if rows.itemsize != 4 or sys.byteorder != "little":
            raise ValueError("Unexpected host")
        for i in range(k * (WIDTH + 1), (k + 1) * (WIDTH + 1)):
            rows[i] = -rows[i]
        result[a] = body + rows.tobytes()
    if len(set(result.values())) != len(result):
        raise ValueError("Duplicate heads")
    return result


def candidates(c):
    time.checked(c)
    sites = axes.checked(c)["sites"]
    return install(
        head(c, BASE).read_bytes(),
        {m: axes.path(c, m).read_bytes() for m in axes.METHODS},
        sites,
    )


def config(c):
    return {
        "program": checksum(SCRIPT),
        "native": [runner.native(k).built() for k in runner.KINDS],
        "baseline": read(time.marker(c))["digest"],
        "prior": checksum(head(c, BASE)),
        "axes": read(axes.marker(c))["digest"],
        "design": checksum(order.SCRIPT),
    }


def checked(c, file=None):
    doc = axes.STORE.load(file or marker(c), config(c))
    items = candidates(c)
    if set(doc) != set(EDITS) or any(
        (doc[a] != checksum(head(c, a)) or head(c, a).read_bytes() != v)
        for a, v in items.items()
    ):
        raise ValueError("Wrong physical edit")
    return doc


def prepare(c):
    if marker(c).exists():
        return checked(c)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(c)
    items = candidates(c)
    for a, raw in items.items():
        head(c, a).write_bytes(raw)
    axes.STORE.save(
        marker(c),
        cfg,
        {a: checksum(head(c, a)) for a in EDITS},
        lambda p: checked(c, p),
    )
    print(
        "Installed and reloaded", c, {a: len(v) for a, v in items.items()}, flush=True
    )


model = SimpleNamespace(
    cap=time.cap,
    head=head,
    marker=marker,
    ORDER=ORDER,
    BASE=BASE,
    RESET=RESET,
    BOTH=LABEL,
    EDITS=EDITS,
    checked=checked,
    old=SimpleNamespace(ROUTE=time.MASK),
)
sessions = isolated(time.prior.s.earlier.prev.layout.trial)
sessions.SCRIPT, sessions.fit, sessions.parent = SCRIPT, model, time.sessions.engine
(
    sessions.engine.SCRIPT,
    sessions.engine.ROOT,
    sessions.engine.fit,
    sessions.engine.ORDER,
    sessions.engine.runner,
) = (SCRIPT, ROOT / "sessions", model, ORDER, runner)
sessions.test.SCRIPT, sessions.test.ROOT, sessions.test.fit, sessions.test.runner = (
    SCRIPT,
    ROOT / "guards",
    model,
    runner,
)
sessions.COMPARE = ORDER
trial = isolated(order.original_trial)
trial.SCRIPT, trial.fit, trial.PANEL = SCRIPT, model, PANEL
(
    trial.trial.SCRIPT,
    trial.trial.ROOT,
    trial.trial.fit,
    trial.trial.runner,
    trial.trial.PANELS,
) = (SCRIPT, ROOT / "replies", model, runner, (PANEL,))
trial.inputs = trial.trial.inputs = order.inputs


def validate(raw):
    if set(raw) != set(ORDER) or raw[BASE] != raw[RESET]:
        raise ValueError("Missing intervention or rollback")
    for responses in zip(*(raw[a] for a in ORDER), strict=True):
        compare = {}
        for answer in responses:
            first = answer[0][0]
            if compare.setdefault(first, answer) != answer:
                raise ValueError("Changed later tokens despite equal starting token")


def verify(c):
    checked(c)
    z = trial.stage(c)
    earlier = time.trial.stage(c).checked(time.PANEL, time.MASK)
    original = z.checked(PANEL, BASE)
    if original[0][:384] != earlier[0]:
        raise ValueError("Mismatched omission baseline")
    if any(z.checked(PANEL, a)[1] != original[1] for a in ORDER):
        raise ValueError("Changed comparison")
    validate({a: z.checked(PANEL, a)[0] for a in ORDER})


trial.verify = verify


def verify_logic(c, p):
    checked(c)
    z = sessions.test.stage(c, p)
    before = z.checked(p, BASE)[:2]
    if (
        before != time.sessions.test.stage(c, p).checked(p, time.MASK)[:2]
        or before != z.checked(p, RESET)[:2]
        or any(z.checked(p, a)[1] != before[1] for a in EDITS)
    ):
        raise ValueError("Changed reasoning control")


sessions.verify_logic = verify_logic


def jobs(c):
    from campaign import Work

    driver = time.cap.twin.job(time.cap.twin.CUTS[0]).command[:-2]
    yield Work(
        "evidence-reader-install-" + c,
        marker(c),
        ("python3", "-B", SCRIPT.name, c, "prepare"),
        (axes.marker(c), time.marker(c), runner.native(runner.TOOLS).BUILD),
    )
    deps = [marker(c), time.trial.marker(c), order.trial.marker(c)]
    for a in ORDER:
        dest = trial.stage(c).marker(PANEL, a)
        yield Work(
            "evidence-reader-reply-" + c + "-" + a,
            dest,
            (*driver, SCRIPT.name, c, "reply", a),
            tuple(deps),
        )
        deps.append(dest)
    deps.append(time.sessions.engine.marker(c))
    for a in ORDER:
        dest = sessions.engine.stage(c).marker(a)
        yield Work(
            "evidence-reader-session-" + c + "-" + a,
            dest,
            (*driver, SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(dest)
    for p in (sessions.REPLAY, *sessions.logic.prior.PANELS):
        dest = sessions.test.marker(c, p)
        yield Work(
            "evidence-reader-guard-" + c + "-" + p,
            dest,
            (*driver, SCRIPT.name, c, p),
            (*deps, time.sessions.test.marker(c, p)),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, key, *args = sys.argv[1:]
        if key == "prepare":
            prepare(c)
        elif key == "reply":
            trial.run(c, *args)
        elif key in sessions.logic.PANELS:
            sessions.independent(c, key)
        else:
            sessions.run(c, key)
