"""Cross a frozen three-row edit with its generation step."""

import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_domain_trial as earlier
import dense_three_operation_time as runner
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

prior = earlier.fit
f, cap = prior.f, prior.f.cap
SCRIPT = Path(__file__)
ROOT = prior.ROOT / "timing"
BASE, FULL, FIRST, LATER, MASK, COMBINED, RESET = ORDER = (
    "original",
    "projected",
    "start",
    "later",
    "omit",
    "omit-projected",
    "rollback",
)
EDITS = ORDER[1:-1]
ROWS = prior.ROWS
OPEN = (FULL, FIRST, COMBINED)
POLICY = f.OFFSET - f.source.HEADER.size - 7 * f.source.W * 4


def marker(c):
    if c not in cap.CUTS:
        raise ValueError("Unknown cut")
    return ROOT / (c + ".json")


def head(c, a):
    if a in (BASE, RESET):
        return prior.head(c, prior.BASE)
    if a == FULL:
        return prior.head(c, prior.PROJECT)
    if a not in ORDER:
        raise ValueError("Unsupported treatment")
    return ROOT / (c + "-" + a + ".head")


def install(before, after):
    if (
        len(before) != f.LENGTH + 8 + 9 * 4 * f.source.W
        or len(before) != len(after)
        or before[: ROWS.start] != after[: ROWS.start]
        or before[ROWS.stop :] != after[ROWS.stop :]
        or struct.unpack_from("<i", before, POLICY)[0] != 4
        or before == after
    ):
        raise ValueError("Expected distinct three-row treatments")

    def build(initial, other=None):
        code = 5 if other is not None else 6
        extra = other[ROWS] if other is not None else b""
        return (
            initial[:POLICY] + struct.pack("<i", code) + initial[POLICY + 4 :] + extra
        )

    return {
        FIRST: build(after, before),
        LATER: build(before, after),
        MASK: build(before),
        COMBINED: build(after),
    }


def config(c):
    prior.checked(c)
    return {
        "driver": checksum(SCRIPT),
        "native": [runner.native(k).built() for k in runner.KINDS],
        "parent": read(prior.marker(c))["digest"],
        "source": [checksum(head(c, a)) for a in (BASE, FULL)],
    }


def candidates(c):
    return install(head(c, BASE).read_bytes(), head(c, FULL).read_bytes())


def checked(c, file=None):
    doc = f.STORE.load(file or marker(c), config(c))
    expected = candidates(c)
    if (
        set(doc) != set(expected)
        or len(set(doc.values())) != 4
        or any(
            raw != head(c, a).read_bytes() or doc[a] != checksum(head(c, a))
            for a, raw in expected.items()
        )
    ):
        raise ValueError("Unexpected timing condition")
    return doc


def prepare(c):
    ROOT.mkdir(parents=True, exist_ok=True)
    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    heads = candidates(c)
    for a, raw in heads.items():
        head(c, a).write_bytes(raw)
    f.STORE.save(
        marker(c),
        cfg,
        {a: checksum(head(c, a)) for a in heads},
        lambda file: checked(c, file),
    )
    print("Verified timing heads", c, {a: len(b) for a, b in heads.items()}, flush=True)


model = SimpleNamespace(
    cap=cap,
    head=head,
    marker=marker,
    ORDER=ORDER,
    BASE=BASE,
    RESET=RESET,
    BOTH=COMBINED,
    EDITS=EDITS,
    checked=checked,
    old=SimpleNamespace(ROUTE=prior.BASE),
)
sessions = isolated(prior.s.earlier.prev.layout.trial)
sessions.SCRIPT, sessions.fit, sessions.parent = SCRIPT, model, prior.sessions.engine
(
    sessions.engine.SCRIPT,
    sessions.engine.ROOT,
    sessions.engine.fit,
    sessions.engine.ORDER,
    sessions.engine.runner,
) = SCRIPT, ROOT / "sessions", model, ORDER, runner
sessions.test.SCRIPT, sessions.test.ROOT, sessions.test.fit, sessions.test.runner = (
    SCRIPT,
    ROOT / "guards",
    model,
    runner,
)
sessions.COMPARE = (BASE, FULL, MASK, COMBINED, RESET)
trial = isolated(earlier)
trial.SCRIPT, trial.fit = SCRIPT, model
trial.trial.SCRIPT, trial.trial.ROOT, trial.trial.fit, trial.trial.runner = (
    SCRIPT,
    ROOT / "replies",
    model,
    runner,
)
trial.inputs = trial.trial.inputs = earlier.inputs
PANEL = earlier.PANEL


def validate(raw):
    for seq in zip(*(raw[a] for a in ORDER), strict=True):
        before, after, start, later, omit, both, restored = seq
        if before != restored or any(
            v[0][0] != (after if a in OPEN else before)[0][0]
            for a, v in zip(ORDER, seq, strict=True)
        ):
            raise ValueError("Incorrect first token or restoration")
        if before[0][0] == after[0][0] and (
            start != before or later != after or omit != both
        ):
            raise ValueError(
                "Changed continuation despite identical first token and weights"
            )


def verify(c):
    checked(c)
    z = trial.stage(c)
    b = earlier.stage(c)
    for a in (BASE, FULL):
        if z.checked(PANEL, a)[:2] != b.checked(PANEL, a)[:2]:
            raise ValueError("Recompiled reference changed")
    if any(z.checked(PANEL, a)[1] != z.checked(PANEL, BASE)[1] for a in ORDER):
        raise ValueError("Changed comparison")
    validate({a: z.checked(PANEL, a)[0] for a in ORDER})


trial.verify = verify
confirm = sessions.verify


def verify_sessions(c):
    confirm(c)
    z = sessions.engine.stage(c)
    old = prior.sessions.engine.stage(c)
    if not sessions.unchanged(old.checked(prior.PROJECT), z.checked(FULL)):
        raise ValueError("Projected session baseline changed")


sessions.verify = verify_sessions


def verify_logic(c, p):
    checked(c)
    z = sessions.test.stage(c, p)
    old = prior.sessions.test.stage(c, p)
    before = z.checked(p, BASE)[:2]
    if (
        before != old.checked(p, prior.BASE)[:2]
        or before != z.checked(p, RESET)[:2]
        or z.checked(p, FULL)[:2] != old.checked(p, prior.PROJECT)[:2]
        or any(z.checked(p, a)[1] != before[1] for a in sessions.COMPARE)
    ):
        raise ValueError("Logic baseline or comparison changed")


sessions.verify_logic = verify_logic


def jobs(c):
    from campaign import Work

    driver = cap.twin.job(cap.twin.CUTS[0]).command[:-2]
    yield Work(
        "operation-time-prepare-" + c,
        marker(c),
        ("python3", "-B", SCRIPT.name, c, "prepare"),
        (prior.marker(c), runner.native(runner.TOOLS).BUILD),
    )
    deps = [marker(c), earlier.marker(c)]
    for a in ORDER:
        dest = trial.stage(c).marker(PANEL, a)
        yield Work(
            "operation-time-reply-" + c + "-" + a,
            dest,
            (*driver, SCRIPT.name, c, "reply", a),
            tuple(deps),
        )
        deps.append(dest)
    deps.append(prior.sessions.engine.marker(c))
    for a in ORDER:
        dest = sessions.engine.stage(c).marker(a)
        yield Work(
            "operation-time-session-" + c + "-" + a,
            dest,
            (*driver, SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(dest)
    for p in (sessions.REPLAY, *sessions.logic.prior.PANELS):
        dest = sessions.test.marker(c, p)
        yield Work(
            "operation-time-guard-" + c + "-" + p,
            dest,
            (*driver, SCRIPT.name, c, p),
            (*deps, prior.sessions.test.marker(c, p)),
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
