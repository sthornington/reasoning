"""Keep the mean opening score and remove sensitivity to subject matter."""

import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_domain_capture as capture
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
data, s = capture.data, capture.s
f = s.f
ROOT = data.ROOT / "fit"
BASE, PLAIN, PROJECT, MIX, RESET = ORDER = (
    "original",
    "direct",
    "projected",
    "mixed",
    "rollback",
)
EDITS = ORDER[1:-1]
ROWS = slice(f.OFFSET, f.OFFSET + 3 * f.WIDTH)
RIDGE = 0.1
SEED = 814540
TRAIN = 3 * 960 + 1512 + 1104


def marker(c):
    if c not in f.cap.CUTS:
        raise ValueError("Unknown deployment")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown treatment")
    if a in (BASE, RESET):
        return s.head(c, s.BOTH)
    return ROOT / (c + "-" + a + ".head")


def config(c):
    s.checked(c)
    return {
        "script": checksum(SCRIPT),
        "prior": read(s.marker(c))["digest"],
        "parent": checksum(head(c, BASE)),
        "capture": read(capture.marker(c))["digest"],
        "panel": read(data.READY)["digest"],
        "ridge": RIDGE,
        "seed": SEED,
    }


def means(x, mixed):
    import numpy as np

    if x.ndim != 2 or len(x) != data.TRAIN:
        raise ValueError("Invalid calibration input")
    cube = x.reshape(data.TOPICS, -1, x.shape[1])
    if mixed:
        rng = np.random.default_rng(SEED)
        # Preserve every history exactly once in each mixture.
        take = np.stack([rng.permutation(data.TOPICS) for _ in range(cube.shape[1])]).T
        cube = cube[take, np.arange(cube.shape[1])]
    centers = cube.mean(axis=1)
    return centers - centers.mean(axis=0)


def correction(design, solve, centers, w):
    import numpy as np

    # Apply (X'X + ridge I)^-1 to each nuisance direction by the dual identity.
    dual = (centers.T - design.T @ solve(design @ centers.T)) / RIDGE
    metric = centers @ dual
    if not np.allclose(metric, metric.T, atol=1e-9):
        raise ValueError("Unstable metric")
    coeff = np.linalg.pinv(metric, rcond=1e-10, hermitian=True) @ (centers @ w)
    value = w - dual @ coeff
    if np.max(np.abs(centers @ value)) > 1e-7 or not np.isfinite(value).all():
        raise ValueError("Unremoved topic response")
    return value


def learn(x, roles, calibration):
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    if (
        len(x) != len(roles)
        or not np.all((roles >= -1) & (roles < 23))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Mismatched training matrix")
    y = (roles[:, None] == np.arange(3)).astype(float)
    y -= y.mean(axis=1, keepdims=True)
    gram = x @ x.T
    gram.flat[:: len(x) + 1] += RIDGE
    factor = cho_factor(gram, overwrite_a=True)
    del gram

    def solve(rhs):
        return cho_solve(factor, rhs)

    w = x.T @ solve(y)
    result = {
        PLAIN: w,
        PROJECT: correction(x, solve, means(calibration, False), w),
        MIX: correction(x, solve, means(calibration, True), w),
    }
    if any(not np.allclose(v.sum(axis=1), 0, atol=1e-8) for v in result.values()):
        raise ValueError("Opening mean changed")
    return result


def pairs(flag):
    if flag not in (1, 2, 4):
        raise ValueError("Unknown intervention")
    return [(i, i ^ flag) for i in range(8) if not i & flag]


def paired(hits, roles):
    if len(hits) != len(roles) or not len(hits) or len(hits) % 8:
        raise ValueError("Incomplete test")
    change = stable = groups = 0
    for start in range(0, len(hits), 8):
        if list(roles[start : start + 8]) != [0, 0, 0, 0, 1, 1, 2, 2]:
            raise ValueError("Evidence mismatch")
        groups += int(all(hits[start : start + 8]))
        for flag in (4, 2, 1):
            for i, j in pairs(flag):
                if hits[start + i] and hits[start + j]:
                    if roles[start + i] == roles[start + j]:
                        stable += 1
                    else:
                        change += 1
    return [int(sum(hits)), change, stable, groups]


def held_roles():
    return [
        min(2, f.source.TAGS.index(q["gold"].split()[0]))
        for q in data.questions(data.checked()["names"])
    ]


def measure(held, truth, x, payload):
    import numpy as np

    counts = s.earlier.assess(held, truth, payload)
    matrix = np.frombuffer(
        payload, dtype="<f4", offset=f.OFFSET, count=25 * f.source.D
    ).reshape(25, -1)
    scores = x @ matrix.T
    actions = scores[:, :23]
    winner = actions.argmax(axis=1)
    gate = scores[:, 24] >= s.earlier.probe.diag.probe.DETECT
    passed = gate & (actions.max(axis=1) >= s.earlier.probe.diag.probe.MINIMUM)
    correct = winner == np.array(held_roles())
    detail = []
    for k in range(2):
        z = slice(k * 192, (k + 1) * 192)
        detail.extend(
            [
                int(gate[z].sum()),
                int(correct[z].sum()),
                *paired((correct & passed)[z], held_roles()[z]),
            ]
        )
    return counts + detail


def checked(c, file=None):
    import array
    import math

    doc = f.STORE.load(file or marker(c), config(c))
    parent = head(c, BASE).read_bytes()
    if (
        set(doc["files"]) != set(EDITS)
        or set(doc["held"]) != set(ORDER[:-1])
        or len(set(doc["files"].values()) | {checksum(head(c, BASE))}) != 4
    ):
        raise ValueError("Incomplete study")
    for a in EDITS:
        raw = head(c, a).read_bytes()
        if (
            len(parent) != len(raw)
            or checksum(head(c, a)) != doc["files"][a]
            or raw[: ROWS.start] != parent[: ROWS.start]
            or raw[ROWS.stop :] != parent[ROWS.stop :]
        ):
            raise ValueError("Unregistered edit")
        before, after = (array.array("f", b[ROWS]) for b in (parent, raw))
        d = f.source.D
        for i in range(d):
            delta = sum(after[j] - before[j] for j in (i, i + d, i + 2 * d))
            if not math.isfinite(delta) or abs(delta) > 2e-6:
                raise ValueError("Common score moved")
    for counts in doc["held"].values():
        limits = [384, 372, 120, 60, 36, 120, 60, 36] + [
            192,
            192,
            192,
            144,
            144,
            24,
        ] * 2
        if any(not 0 <= v <= n for v, n in zip(counts, limits, strict=True)):
            raise ValueError("Invalid diagnostic")
    return doc


def fit(c):
    import numpy as np

    cfg = config(c)

    def load(module):
        a = np.fromfile(module.checked(c), dtype="<f4", count=module.N * f.source.D)
        return f.source.f.gate.normalize(a.reshape(module.N, -1).astype(float))

    new, old, measured = load(s.orig), load(f.capture), load(capture)
    labels = np.array(s.orig.examples()[1])
    original, train = f.labels()
    original = np.where(np.isin(original, (14, 18)), 6, original)
    n = data.d.N
    x = np.vstack(
        (
            new[: s.orig.TRAIN],
            *(load(s.capture.stage(t))[:n] for t in s.data.TRAIN),
            old[train],
        )
    )
    roles = np.concatenate(
        (labels[: s.orig.TRAIN], labels[:n], labels[:n], original[train])
    )
    if len(x) != TRAIN or n != 960 or not np.all(np.isin(roles[:n], [0, 1, 2])):
        raise ValueError("Invalid opening sample")
    weights = learn(x, roles, measured[: data.TRAIN])
    del x
    parent = head(c, BASE).read_bytes()
    anchor = (
        np.frombuffer(parent[ROWS], dtype="<f4")
        .reshape(3, -1)
        .astype(float)
        .mean(axis=0)
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    files = {}
    for a, v in weights.items():
        payload = (anchor + v.T).astype("<f4").tobytes()
        head(c, a).write_bytes(parent[: ROWS.start] + payload + parent[ROWS.stop :])
        files[a] = checksum(head(c, a))
    held = np.vstack((old[~train], new[s.orig.TRAIN :]))
    truth = np.concatenate((original[~train], labels[s.orig.TRAIN :]))
    results = {
        a: measure(held, truth, measured[data.TRAIN :], head(c, a).read_bytes())
        for a in ORDER[:-1]
    }
    if results[BASE][:8] != s.checked(c)["held"][s.BOTH][:8]:
        raise ValueError("Inconsistent baseline")
    f.STORE.save(
        marker(c), cfg, {"files": files, "held": results}, lambda file: checked(c, file)
    )
    print("Verified domain diagnostics", c, results, flush=True)


model = SimpleNamespace(
    cap=f.cap,
    head=head,
    marker=marker,
    ORDER=ORDER,
    BASE=BASE,
    RESET=RESET,
    BOTH=PROJECT,
    EDITS=EDITS,
    checked=checked,
    old=SimpleNamespace(ROUTE=s.BOTH),
)
sessions = isolated(s.earlier.prev.layout.trial)
sessions.SCRIPT, sessions.fit, sessions.parent = SCRIPT, model, s.sessions.engine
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
sessions.COMPARE = ORDER


def verify_logic(c, p):
    checked(c)
    z = sessions.test.stage(c, p)
    before = z.checked(p, BASE)[:2]
    if (
        before != s.sessions.test.stage(c, p).checked(p, s.BOTH)[:2]
        or before != z.checked(p, RESET)[:2]
        or any(before[1] != z.checked(p, a)[1] for a in EDITS)
    ):
        raise ValueError("Changed underlying comparison")


sessions.verify_logic = verify_logic


def fit_job(c):
    from campaign import Work

    return Work(
        "domain-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--domain-fit", c, "fit"),
        (s.marker(c), capture.marker(c)),
    )


def jobs(c):
    from campaign import Work

    driver = f.cap.twin.job(f.cap.twin.CUTS[0]).command[:-2]
    deps = [marker(c), s.sessions.engine.marker(c)]
    for a in ORDER:
        dest = sessions.engine.stage(c).marker(a)
        yield Work(
            "domain-session-" + c + "-" + a,
            dest,
            (*driver, SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(dest)
    for p in (sessions.REPLAY, *sessions.logic.prior.PANELS):
        dest = sessions.test.marker(c, p)
        yield Work(
            "domain-guard-" + c + "-" + p,
            dest,
            (*driver, SCRIPT.name, c, p),
            (*deps, s.sessions.test.marker(c, p)),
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
