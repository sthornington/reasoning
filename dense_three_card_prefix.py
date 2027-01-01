"""Train the card location to ignore a digit it has just written."""

import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import dense_three_locator as earlier
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = earlier.ROOT / "prefix"
d, cap, diag = earlier.d, earlier.capture, earlier.diag
f = earlier.f
BASE, SHORT, CONTROL, FULL, RESET = ORDER = (
    "joint",
    "short",
    "duplicate",
    "prefix",
    "rollback",
)
EDITS = ORDER[1:-1]


@cache
def inputs():
    source = cap.source
    cmd = source.c.cmd
    pairs = {tuple(x): y for x, y, t in source.c.train() if t in source.TAGS[2:]}
    seq = source.c.s.checked()
    pairs.update(
        {
            tuple(seq[r["index"]][0]): r["ids"]
            for r in cmd.checked()[cmd.N_TRAIN :]
            if r["kind"] in source.TAGS[2:]
        }
    )
    rows = []
    for x, where in cap.cases():
        y = list(pairs[tuple(x)])
        if (
            y[0] not in (diag.YES, diag.NO)
            or y[1] != 1032
            or y[2:5] != x[where[0] : where[0] + 3]
            or len(x) + 3 >= 488
        ):
            raise ValueError("Altered card example")
        rows.append([0, 0, *x, *y[:3]])
    return rows


def states(c):
    cap.marker(c)
    return ROOT / (c + "-states.json")


def state_config(c):
    d.checked(c)
    return {
        "source": checksum(SCRIPT),
        "body": read(cap.marker(c))["digest"],
        "native": cap.native.built(),
        "head": checksum(d.head(c, d.FIT)),
        "inputs": digest(inputs()),
    }


def features(c, file=None):
    doc = f.STORE.load(file or states(c), state_config(c))
    path = states(c).with_suffix(".bin")
    if (
        path.stat().st_size != cap.N * 3 * cap.STRIDE
        or checksum(path) != doc["sha"]
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Changed answer prefix")
    return path


def capture(c):
    cfg = state_config(c)
    ROOT.mkdir(exist_ok=True, parents=True)
    seq = inputs()
    physical = d.layout.trial.logic.physical.engine()
    path = states(c).with_suffix(".bin")
    with physical.active(c), TemporaryDirectory(dir="/dev/shm") as folder:
        n, ref, files, _ = physical.deployment(c)
        verify = cap.t.t.c.tr.r.t.a.verify
        verify(ref, files)
        prepare_student([SCRIPT.name])
        raw, seconds = cap.t.t.execute(
            n,
            files,
            seq + [seq[i] for i in cap.REPEAT],
            cap.native.EXE,
            Path(folder) / "prefix.bin",
            d.head(c, d.FIT),
        )
        verify(ref, files)
        rows = []
        with raw.open("rb") as stream:
            for i in [*range(cap.N), *cap.REPEAT]:
                stream.seek((len(seq[i]) - 5) * cap.STRIDE, 1)
                chunk = stream.read(3 * cap.STRIDE)
                if len(chunk) != 3 * cap.STRIDE:
                    raise ValueError("Incomplete prefix")
                rows.append(chunk)
            sec, kib = cap.t.b.STATS.unpack(stream.read())
        if (
            not 0 < sec < 7200
            or not 1 < kib < 128 * 2**20
            or rows[cap.N :] != [rows[i] for i in cap.REPEAT]
        ):
            raise ValueError("Unstable prefix states")
        path.write_bytes(b"".join(rows[: cap.N]))
    f.STORE.save(
        states(c),
        cfg,
        {"sha": checksum(path), "seconds": seconds},
        lambda file: features(c, file),
    )
    print("Verified prefix states", c, len(seq), flush=True)


def marker(c):
    cap.marker(c)
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown prefix edit")
    if a in (BASE, RESET):
        return earlier.head(c, earlier.BOTH)
    return ROOT / (c + "-" + a + ".head")


def config(c):
    earlier.checked(c)
    return {
        "driver": checksum(SCRIPT),
        "states": read(states(c))["digest"],
        "parent": read(earlier.marker(c))["digest"],
        "joint": checksum(head(c, BASE)),
        "solver": checksum(f.source.f.SCRIPT),
    }


def checked(c, file=None):
    doc = f.STORE.load(file or marker(c), config(c))
    source = head(c, BASE).read_bytes()
    sl = earlier.field(0)
    if (
        set(doc["files"]) != set(EDITS)
        or len(set(doc["files"].values()) | {checksum(head(c, BASE))}) != 4
        or set(doc["held"]) != set(ORDER[:-1])
    ):
        raise ValueError("Missing or identical arm")
    for a in EDITS:
        raw = head(c, a).read_bytes()
        if (
            raw[: sl.start] != source[: sl.start]
            or raw[sl.stop :] != source[sl.stop :]
            or checksum(head(c, a)) != doc["files"][a]
        ):
            raise ValueError("Non-card weights changed")
    for values in doc["held"].values():
        if len(values) != 3 or not all(0 <= v <= cap.N - cap.TRAIN for v in values):
            raise ValueError("Invalid held prefix counts")
    return doc


def treatment(x, n, arm):
    import numpy as np

    if arm not in EDITS:
        raise ValueError("Invalid objective")
    length = n + (2 if arm == SHORT else 3)
    z = x.copy()
    if arm == CONTROL:
        ix = np.arange(len(n))
        z[ix, n + 2] = z[ix, n + 1]
    return z, length


def fit(c):
    import numpy as np

    cfg = config(c)
    cases = cap.cases()
    n = np.array([len(x) for x, _ in cases])
    y = np.array([v[0] for _, v in cases])
    x = np.zeros((cap.N, n.max() + 3, f.source.W), np.float32)
    with cap.checked(c).open("rb") as src, features(c).open("rb") as extra:
        for i, size in enumerate(n):
            prompt = np.fromfile(src, dtype="<f4", count=size * f.source.W).reshape(
                size, -1
            )
            emitted = np.fromfile(extra, dtype="<f4", count=3 * f.source.W).reshape(
                3, -1
            )
            x[i, : size + 3] = f.source.f.gate.normalize(np.vstack([prompt, emitted]))
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite location")
    files = {}
    sl = earlier.field(0)
    base = head(c, BASE).read_bytes()
    for a in EDITS:
        z, length = treatment(x[: cap.TRAIN], n[: cap.TRAIN], a)
        key = f.source.f.optimize(z, y[: cap.TRAIN], length)
        head(c, a).write_bytes(base[: sl.start] + key.tobytes() + base[sl.stop :])
        files[a] = checksum(head(c, a))
        del z
    held = {}
    for a in ORDER[:-1]:
        w = np.frombuffer(head(c, a).read_bytes()[sl], dtype="<f4")
        counts = []
        for k in (0, 2, 3):
            counts.append(
                sum(
                    int((x[i, : n[i] + k] @ w).argmax() == y[i])
                    for i in range(cap.TRAIN, cap.N)
                )
            )
        held[a] = counts
    f.STORE.save(
        marker(c), cfg, {"files": files, "held": held}, lambda file: checked(c, file)
    )
    print(
        "Original card retained before, during and after first digit",
        c,
        held,
        flush=True,
    )


probe = isolated(d)
probe.SCRIPT, probe.ROOT, probe.ORDER, probe.marker, probe.head, probe.checked = (
    SCRIPT,
    ROOT,
    ORDER,
    marker,
    head,
    checked,
)


def probe_check(c, file=None):
    doc = f.STORE.load(file or probe.assisted(c), probe.probe_config(c))
    data = {}
    for a in ORDER:
        path = probe.batch(c, a)
        if doc[a] != diag.hashes(path):
            raise ValueError("Changed prefix replies")
        item = diag.parse(path, diag.BOTH, d.layout.trial.engine.stage(c))
        if a == BASE:
            original = earlier.probe.batch(c, earlier.BOTH)
            if (
                diag.hashes(original)
                != read(earlier.probe.assisted(c))["data"][earlier.BOTH]
                or item[:3]
                != diag.parse(original, diag.BOTH, d.layout.trial.engine.stage(c))[:3]
            ):
                raise ValueError("Joint baseline changed")
        else:
            if item[0] != data[BASE][0]:
                raise ValueError("Evidence changed")
            for i, trace in enumerate(item[2]):
                old = data[BASE][2][i][0]
                got = trace[0]
                if (
                    got[:7] + got[8:] != old[:7] + old[8:]
                    or item[1][i][0][:2] != data[BASE][1][i][0][:2]
                ):
                    raise ValueError(
                        "Unexpected change to comparison or first two tokens"
                    )
            if a == RESET and item[:3] != data[BASE][:3]:
                raise ValueError("Failed prefix rollback")
        data[a] = item
    return data


probe.probe_check = probe_check
model = SimpleNamespace(
    cap=f.cap,
    head=head,
    marker=marker,
    ORDER=ORDER,
    BASE=BASE,
    RESET=RESET,
    BOTH=FULL,
    EDITS=EDITS,
    checked=checked,
    old=SimpleNamespace(ROUTE=earlier.BOTH),
)
sessions = isolated(d.layout.trial)
sessions.SCRIPT, sessions.fit, sessions.parent = SCRIPT, model, earlier.sessions.engine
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
sessions.COMPARE = (BASE, FULL, RESET)


def verify_logic(c, p):
    checked(c)
    z = sessions.test.stage(c, p)
    before = z.checked(p, BASE)[:2]
    if (
        before != earlier.sessions.test.stage(c, p).checked(p, earlier.BOTH)[:2]
        or before != z.checked(p, RESET)[:2]
        or before[1] != z.checked(p, FULL)[1]
    ):
        raise ValueError("Reasoning control changed")


sessions.verify_logic = verify_logic


def jobs(c):
    from campaign import Work

    driver = f.cap.twin.job(f.cap.twin.CUTS[0]).command[:-2]
    yield Work(
        "card-prefix-capture-" + c,
        states(c),
        (*driver, SCRIPT.name, c, "capture"),
        (cap.marker(c), cap.native.BUILD),
    )
    yield Work(
        "card-prefix-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--card-prefix", c, "fit"),
        (states(c), earlier.marker(c)),
    )
    yield Work(
        "card-prefix-replay-" + c,
        probe.assisted(c),
        (*driver, SCRIPT.name, c, "probe"),
        (marker(c), earlier.probe.assisted(c)),
    )
    deps = [marker(c), probe.assisted(c), earlier.sessions.engine.marker(c)]
    for a in ORDER:
        path = sessions.engine.stage(c).marker(a)
        yield Work(
            "card-prefix-session-" + c + "-" + a,
            path,
            (*driver, SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(path)
    for p in (d.layout.trial.REPLAY, *d.layout.trial.logic.prior.PANELS):
        path = sessions.test.marker(c, p)
        yield Work(
            "card-prefix-guard-" + c + "-" + p,
            path,
            (*driver, SCRIPT.name, c, p),
            (*deps, earlier.sessions.test.marker(c, p)),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, key = sys.argv[1:]
        if key == "capture":
            capture(c)
        elif key == "fit":
            fit(c)
        elif key == "probe":
            probe.probe(c)
        elif key in d.layout.trial.logic.PANELS:
            sessions.independent(c, key)
        else:
            sessions.run(c, key)
