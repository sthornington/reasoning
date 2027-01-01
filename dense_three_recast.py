"""Align scores for matched activation changes and verify each physical intervention."""

import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_recast_capture as capture
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
earlier, orig, data = capture.earlier, capture.orig, capture.data
f = earlier.f
ROOT = capture.ROOT / "align"
BASE, GATE, SLOTS, BOTH, REVERSE, RESET = ORDER = (
    "original",
    "detector",
    "actions",
    "combined",
    "opposite",
    "rollback",
)
EDITS = ORDER[1:-1]
RIDGE = 0.01
MASK = (*range(23), 24)


def marker(c):
    if c not in f.cap.CUTS:
        raise ValueError("Unknown size")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown alignment")
    if a in (BASE, RESET):
        return earlier.head(c, earlier.JOINT)
    return ROOT / (c + "-" + a + ".head")


def config(c):
    earlier.checked(c)
    return {
        "script": checksum(SCRIPT),
        "modules": [checksum(z.SCRIPT) for z in (capture, earlier, f, f.source)],
        "parent": checksum(head(c, BASE)),
        "inputs": [
            read(z.marker(c))["digest"]
            for z in (orig, f.capture, *map(capture.stage, data.TRAIN))
        ],
        "ridge": RIDGE,
        "rows": list(MASK),
    }


def solve(base, topics, guard, rows):
    import numpy as np

    if (
        len(topics) != 2
        or any(z.shape != base.shape for z in topics)
        or not len(base)
        or not len(guard)
        or guard.shape[1] != base.shape[1]
        or rows.shape != (24, base.shape[1])
    ):
        raise ValueError("Mismatched topic contrasts")
    design = np.vstack([*(x - base for x in topics), base, guard])
    n = len(base) * 2
    if not np.isfinite(design).all() or np.any(np.linalg.norm(design[:n], axis=1) == 0):
        raise ValueError("Missing effect of changing topic")
    target = np.zeros((len(design), len(rows)))
    target[:n] = -design[:n] @ rows.T
    return f.source.projection(design, target, RIDGE).T


def install(parent, positive, opposite):
    # Keep the signed comparison at index 23 byte-identical.
    if any(len(m) != 24 * f.WIDTH for m in (positive, opposite)):
        raise ValueError("Wrong row payload")
    fitted = f.install(parent, positive[: -f.WIDTH], positive[-f.WIDTH :])
    reversed_fit = f.install(parent, opposite[: -f.WIDTH], opposite[-f.WIDTH :])
    return {
        GATE: fitted[f.GATE],
        SLOTS: fitted[f.SLOTS],
        BOTH: fitted[f.BOTH],
        REVERSE: reversed_fit[f.BOTH],
    }


def extract(payload):
    return payload[earlier.NEW] + payload[f.LENGTH - f.WIDTH : f.LENGTH]


def checked(c, file=None):
    import array
    import math

    doc = f.STORE.load(file or marker(c), config(c))
    before = head(c, BASE).read_bytes()
    forward, reverse = (extract(head(c, a).read_bytes()) for a in (BOTH, REVERSE))
    proposal = install(before, forward, reverse)
    if (
        set(doc["files"]) != set(EDITS)
        or len(set(doc["files"].values()) | {checksum(head(c, BASE))}) != len(ORDER) - 1
        or set(doc["held"]) != set(ORDER[:-1])
    ):
        raise ValueError("Incomplete alignments")
    for a, raw in proposal.items():
        if raw != head(c, a).read_bytes() or checksum(head(c, a)) != doc["files"][a]:
            raise ValueError("Unregistered weight edit")
    rows = (array.array("f", v) for v in (extract(before), forward, reverse))
    if not all(
        math.isfinite(x + y + z)
        and abs((y + z) - 2 * x) <= 2e-7 * max(abs(x), abs(y), abs(z))
        for x, y, z in zip(*rows, strict=True)
    ):
        raise ValueError("Unmatched reversal")
    for measures in doc["held"].values():
        if any(
            not 0 <= v <= n
            for v, n in zip(
                measures,
                (384, 372, 120, 60, 36, 120, 60, 36, 120, 120, 120, 120),
                strict=True,
            )
        ):
            raise ValueError("Invalid test size")
    return doc


def assess(x, truth, payload):
    import numpy as np

    values = earlier.assess(x, truth, payload)
    w = np.frombuffer(extract(payload), dtype="<f4").reshape(24, -1)
    scores = x[756:] @ w.T
    for start in (0, 120):
        part = scores[start : start + 120]
        values.extend(
            [
                int((part[:, 23] >= earlier.probe.diag.probe.DETECT).sum()),
                int(
                    (
                        part[:, :23].argmax(axis=1) == truth[756 + start : 876 + start]
                    ).sum()
                ),
            ]
        )
    return values


def fit(c):
    import numpy as np

    cfg = config(c)

    def load(z):
        x = np.fromfile(z.checked(c), dtype="<f4", count=z.N * f.source.D).reshape(
            z.N, -1
        )
        return f.source.f.gate.normalize(x.astype(float))

    new, old = load(orig), load(f.capture)
    original, training = f.labels()
    n = orig.TRAIN
    if n != data.N or training.sum() != 1512:
        raise ValueError("Training set changed")
    before = head(c, BASE).read_bytes()
    w = np.frombuffer(extract(before), dtype="<f4").reshape(24, -1).astype(float)
    shift = solve(
        new[:n], [load(capture.stage(t)) for t in data.TRAIN], old[training], w
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    files = {}
    for a, payload in install(
        before, *((w + sign * shift).astype("<f4").tobytes() for sign in (1, -1))
    ).items():
        head(c, a).write_bytes(payload)
        files[a] = checksum(head(c, a))
    held = np.vstack((old[~training], new[n:]))
    corrected = np.where(np.isin(original, (14, 18)), 6, original)
    truth = np.concatenate((corrected[~training], orig.examples()[1][n:]))
    results = {a: assess(held, truth, head(c, a).read_bytes()) for a in ORDER[:-1]}
    if results[BASE][:8] != earlier.checked(c)["held"][earlier.JOINT]:
        raise ValueError("Different pre-edit diagnostics")
    f.STORE.save(
        marker(c), cfg, {"files": files, "held": results}, lambda file: checked(c, file)
    )
    print("Verified topic alignments", c, results, flush=True)


model = SimpleNamespace(
    cap=f.cap,
    head=head,
    marker=marker,
    ORDER=ORDER,
    BASE=BASE,
    RESET=RESET,
    BOTH=BOTH,
    EDITS=EDITS,
    checked=checked,
    old=SimpleNamespace(ROUTE=earlier.JOINT),
)
sessions = isolated(earlier.prev.layout.trial)
sessions.SCRIPT, sessions.fit, sessions.parent = SCRIPT, model, earlier.sessions.engine
(
    sessions.engine.SCRIPT,
    sessions.engine.ROOT,
    sessions.engine.fit,
    sessions.engine.ORDER,
) = SCRIPT, ROOT / "sessions", model, ORDER
sessions.test.SCRIPT, sessions.test.ROOT, sessions.test.fit = (
    SCRIPT,
    ROOT / "guards",
    model,
)
sessions.COMPARE = (BASE, BOTH, REVERSE, RESET)


def verify_logic(c, p):
    checked(c)
    z = sessions.test.stage(c, p)
    before = z.checked(p, BASE)[:2]
    if (
        before != earlier.sessions.test.stage(c, p).checked(p, earlier.JOINT)[:2]
        or before != z.checked(p, RESET)[:2]
        or any(before[1] != z.checked(p, a)[1] for a in (BOTH, REVERSE))
    ):
        raise ValueError("Changed underlying comparison")


sessions.verify_logic = verify_logic


def fit_job(c):
    from campaign import Work

    return Work(
        "recast-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--recast", c, "fit"),
        (earlier.marker(c), *(capture.stage(t).marker(c) for t in data.TRAIN)),
    )


def jobs(c):
    from campaign import Work

    driver = f.cap.twin.job(f.cap.twin.CUTS[0]).command[:-2]
    deps = [marker(c), earlier.sessions.engine.marker(c)]
    for a in ORDER:
        dest = sessions.engine.stage(c).marker(a)
        yield Work(
            "recast-session-" + c + "-" + a,
            dest,
            (*driver, SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(dest)
    for p in (sessions.REPLAY, *sessions.logic.prior.PANELS):
        dest = sessions.test.marker(c, p)
        yield Work(
            "recast-guard-" + c + "-" + p,
            dest,
            (*driver, SCRIPT.name, c, p),
            (*deps, earlier.sessions.test.marker(c, p)),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, key = sys.argv[1:]
        if key == "fit":
            fit(c)
        elif key in sessions.logic.PANELS:
            sessions.independent(c, key)
        else:
            sessions.run(c, key)
