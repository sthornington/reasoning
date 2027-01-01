"""Test whether extending the teacher examples repairs the layer 13 premise signal.

Two older transfer panels become training data for this study only. Compare
each side of the four-channel calculation separately and together. The two
replication panels and the most recent comparison are development tests.
"""

import sys
from functools import cache
from pathlib import Path

import dense_three_bridge as b
from binding_portable import checksum
from width_study import read

w, j = b.w, b.j
m, r, tr = w.m, w.r, w.tr
SCRIPT = Path(__file__)
ROOT = b.ROOT / "coverage"
READY = ROOT / "files.json"
BEFORE, HOW, WHAT, BOTH, RANDOM = "prior", "instruction", "premise", "both", "control"
EDIT = (HOW, WHAT, BOTH, RANDOM)
ZERO, FLIP, RESTORE = "zero", "reverse", "restore"
ORDER = (BEFORE, HOW, WHAT, RANDOM, ZERO, FLIP, BOTH, RESTORE)
VECTOR = {k: b.MID if k == ZERO else b.NEG if k == FLIP else b.MAIN for k in ORDER}
SITE = 26


def supervision(qs, rows):
    """Recover the side from the teacher's decoded decision and the known rule."""
    import numpy as np

    out = []
    for q, (uid, text, _, done, _) in zip(qs, rows, strict=True):
        vote = m.response(q, text)
        if not done or not vote or uid != q.uid:
            raise ValueError("Unusable teacher reply")
        rule = 2 * q.direction - 1
        out.append((rule * vote, rule, -1 if q.code == "ba" else 1))
    return np.array(out, dtype=float)


def fit_targets():
    import numpy as np

    train = tr.questions("train")
    rows = m.product.f.teacher.checked(tr.s.TRAIN)["rows"]
    y = supervision(train, rows)
    if not np.array_equal(m.targets(train, rows)[:, [1, 3, 4]], y):
        raise ValueError("Changed original reader")
    targets, controls = [y], [y]
    sources = (tr.t, tr.trial.prior.second.other.study())
    for name, source in zip(tr.PANEL[1:], sources, strict=True):
        qs = tr.questions(name)
        teacher = source.teacher()
        if list(qs) != list(teacher.s.study()[tr.s.TEST]):
            raise ValueError("Wrong source panel")
        labels = supervision(qs, teacher.checked(tr.s.TEST)["rows"])
        targets.append(labels)
        control = labels.copy()
        # Negate all 12 premise labels together in four of eight problems per kind.
        control[:, 0] *= [1 if m.product.fold(q) % 2 else -1 for q in qs]
        controls.append(control)
    if [len(a) for a in targets] != [288, 384, 384]:
        raise ValueError("Incorrect training size")
    return np.vstack(targets), np.vstack(controls)


def fits(states):
    import numpy as np

    y, scrambled = fit_targets()
    subset = states[: len(y), SITE]
    old = m.reader.readout(subset[:288], y[:288])
    expanded = m.reader.readout(subset, np.column_stack([y, scrambled[:, 0]]))
    return {
        BEFORE: old,
        WHAT: np.column_stack([expanded[:, 0], old[:, 1:]]),
        HOW: np.column_stack([old[:, 0], expanded[:, 1:3]]),
        BOTH: expanded[:, :3],
        RANDOM: expanded[:, [3, 1, 2]],
    }


def measure(qs, pred):
    """All counts use task keys. Each difference compares the same rule and code."""
    import numpy as np

    idx = m.capture.indices(qs)
    if pred.shape != (len(qs), 3) or not np.isfinite(pred).all():
        raise ValueError("Invalid factor estimates")
    truth = np.array(
        [[2 * q.side - 1, 2 * q.direction - 1, -1 if q.code == "ba" else 1] for q in qs]
    )
    scores = truth * pred
    results = {}
    for family in sorted({q.kind for q in qs}):
        indices = idx[[qs[i].kind == family for i in idx[:, 0]]]
        signed = scores[indices]
        p = pred[indices, 0].reshape(-1, 2, 2)
        right = signed.prod(axis=2) > 0
        results[family] = [
            *(int(k) for k in (signed > 0).sum(axis=(0, 1))),
            int((p[:, 1] > p[:, 0]).sum()),
            int(right.sum()),
            int(right.all(axis=1).sum()),
        ]
    return results


def evaluate(weights):
    import numpy as np

    z = r.stage()
    doc = z.checked(m.MODEL, verify=True)
    size = tr.f.W * m.capture.SITES + m.capture.OUTPUTS
    raw = np.memmap(
        z.marker(m.MODEL).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(r.TOTAL + len(z.REPEATS), size),
    )[: r.TOTAL]
    if (
        not np.array_equal(raw[:, -m.capture.OUTPUTS :], doc["rows"])
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Invalid replication states")
    data = raw[:, : -m.capture.OUTPUTS].reshape(r.TOTAL, m.capture.SITES, tr.f.W)
    report = {}
    for i, (label, draw) in enumerate(r.DRAWS.items()):
        qs = draw.study().panel().study()[tr.s.TEST]
        x = m.reader.normalize(data[i * 384 : (i + 1) * 384, SITE])
        report[label] = {k: measure(qs, x @ v) for k, v in weights.items()}
    return report


def update(old, prior, new, scale, idx):
    """Preserve suppression and downstream weights by applying a difference."""
    import numpy as np

    if (
        prior.shape != new.shape
        or prior.shape != (len(scale), 3)
        or not np.all(np.abs(scale) > 0)
    ):
        raise ValueError("Invalid factor geometry")
    p, rule, code = (new - prior).T
    plus, minus = rule + code, rule - code
    result = dict(old)
    for key, delta in [
        (w.G, np.stack((plus, -plus, minus, -minus))),
        (w.U, np.tile(p, (4, 1))),
    ]:
        target = old[key + w.A]
        select = old[key + w.B]
        if (
            target.shape != delta.shape
            or target.dtype != np.dtype("<f2")
            or not np.array_equal(select[idx], np.eye(4))
            or np.count_nonzero(select) != 4
        ):
            raise ValueError("Changed four-channel layout")
        value = (target.astype(float) + 2 * delta / scale).astype("<f2")
        if not np.isfinite(value).all():
            raise ValueError("Adapter overflow")
        result[key + w.A] = value
    return result


def file_for(key):
    if key not in EDIT:
        raise ValueError("Unknown coverage fit")
    return ROOT / (key + ".lora.gguf")


@cache
def sources():
    a, c = tr.t, tr.trial.prior.second.other.study()
    return tuple(s.teacher().marker(tr.s.TEST) for s in (a, c))


def spec():
    return {
        "driver": checksum(SCRIPT),
        "training": w.config(),
        "teachers": [read(k)["digest"] for k in sources()],
        "development": read(r.stage().marker(m.MODEL))["digest"],
        "bridge": read(b.READY)["digest"],
        "base": b.adapter(b.MID)[1],
    }


def files(file=READY, verify=False):
    doc = j.c.load(file, spec())
    ref = b.adapter(b.MID)[1]
    if (
        set(doc["refs"]) != set(EDIT)
        or set(doc["scores"]) != set(r.DRAWS)
        or len({v["adapter"] for v in [ref, *doc["refs"].values()]}) != 1 + len(EDIT)
    ):
        raise ValueError("Incomplete coverage comparison")
    for k, value in doc["refs"].items():
        if (
            value != {**ref, "adapter": value["adapter"]}
            or file_for(k).stat().st_size != b.adapter(b.MID)[2][1].stat().st_size
            or (verify and checksum(file_for(k)) != value["adapter"])
        ):
            raise ValueError("Unequal model costs or changed weights")
    return doc


def fit():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return files(verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = spec()
    b.checked_files()
    _, ref, paths = b.adapter(b.MID)
    verify = tr.r.t.a.verify
    verify(ref, paths)
    weights = fits(m.capture.states(m.MODEL)[0])
    report = evaluate(weights)
    gg = bit_tensors.library()

    def tensors(path):
        rd = gg.GGUFReader(str(path))
        if rd.fields["adapter.lora.alpha"].contents() != 2:
            raise ValueError("Changed LoRA scaling")
        return {t.name: t.data.copy() for t in rd.tensors}

    old = tensors(paths[1])
    norms = [t for t in gg.GGUFReader(str(paths[0])).tensors if t.name == w.N]
    scale = np.sqrt(w.W) * norms[0].data.reshape(-1).astype(float)
    idx = w.checked()["picked"]
    refs = {}
    for key in EDIT:
        new = update(old, weights[BEFORE], weights[key], scale, idx)
        path = file_for(key)
        w.pair.write(gg, path, new)
        loaded = tensors(path)
        if loaded.keys() != new.keys() or any(
            not np.array_equal(new[k], loaded[k]) for k in new
        ):
            raise ValueError("Failed to restore changed tensors")
        refs[key] = {**ref, "adapter": checksum(path)}
    verify(ref, paths)
    j.c.save(READY, cfg, {"refs": refs, "scores": report}, lambda f: files(f, True))
    print("Verified teacher coverage fits and saved controls", len(refs), flush=True)


def marker(name):
    if name not in ORDER:
        raise ValueError("Unknown intervention")
    return ROOT / (name + ".json")


def deployment(name):
    marker(name)
    size, ref, paths = b.adapter(b.MID)
    if name in (BEFORE, RESTORE):
        return size, ref, paths
    key = BOTH if name in (FLIP, ZERO) else name
    return size, files()["refs"][key], (paths[0], file_for(key))


@cache
def test_ids():
    seq = b.inputs(b.FRESH)
    used = {tuple(x) for k in tr.PANEL for x in tr.inputs()[k]}
    if len(used) != 1056 or any(tuple(x) in used for x in seq):
        raise ValueError("Overlap with fitting sequences")
    return seq


def config(name):
    return {
        "fit": read(READY)["digest"],
        "arm": name,
        "weights": deployment(name)[1],
        "reference": b.config(b.FRESH, VECTOR[name]),
    }


def checked(name, file=None):
    dest = marker(name)
    doc = j.c.load(file or dest, config(name))
    raw = dest.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Invalid comparison output")
    out = b.parse(raw.read_bytes(), len(test_ids()))
    if name in (BEFORE, RESTORE) and out[0] != b.checked(b.FRESH, b.MAIN)[0]:
        raise ValueError("Changed reference or failed rollback")
    return out


def run(name):
    dest = marker(name)
    if dest.exists():
        return checked(name)
    cfg = config(name)
    seq = test_ids()
    size, ref, paths = deployment(name)
    verify = tr.r.t.a.verify
    verify(ref, paths)
    raw, seconds = b.d.source.f.v.c.base.native.execute(
        size,
        paths,
        seq + [seq[i] for i in b.d.source.repeats(len(seq))],
        b.EXE,
        dest,
        extra=(b.vector(VECTOR[name]),),
    )
    verify(ref, paths)
    doc = {"sha": checksum(raw), "seconds": seconds}
    raw.replace(dest.with_suffix(".bin"))
    j.c.save(dest, cfg, doc, lambda file: checked(name, file))
    print(
        "Verified single-model replies", name, len(seq), round(seconds, 1), flush=True
    )


def jobs():
    from campaign import Work

    yield Work(
        "coverage-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-coverage"),
        (b.READY, r.DONE, *sources()),
    )
    deps = [READY, b.marker(b.FRESH, b.RESET)]
    for name in ORDER:
        path = marker(name)
        yield Work(
            "coverage-" + name,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, name),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            fit()
        else:
            run(sys.argv[1])
