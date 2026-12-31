"""Distill reversals from the teacher without reading labels or held responses."""

import math
from collections import defaultdict
from pathlib import Path

import dense_switch_teacher as teacher
import dense_switch_trace as r
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s, t, j, c = r.s, r.t, r.j, r.c
solver = t.fit
g = solver.g
SCRIPT = Path(__file__)
STRENGTH = 3.0
VOCAB = ("YES", "NO", "A", "B")
TOKENS = tuple(c.trace.x.TARGETS[k] for k in r.HEADS)


def config():
    return {
        "driver": checksum(SCRIPT),
        "solver": checksum(solver.SCRIPT),
        "writer": checksum(Path(g.__file__)),
        "trace": read(r.marker(c.BASE))["digest"],
        "guards": read(c.marker(c.BASE))["digest"],
        "teacher": read(teacher.marker(s.TRAIN))["digest"],
        "modes": list(r.MODES),
        "penalty": solver.PENALTY,
        "bound": solver.BOUND,
        "strength": STRENGTH,
    }


def sign(q):
    return 1 if q.side == q.direction else -1


def response(q, text):
    yes, no = s.CODES[q.code]
    symbol = text.strip().upper()
    return 1 if symbol == yes else -1 if symbol == no else 0


def projected(qs, votes):
    signed = defaultdict(list)
    seen = set()
    for q, v in zip(qs, votes, strict=True):
        key = (q.group, q.side, q.direction, q.code)
        if (
            key in seen
            or q.code not in s.CODES
            or v not in (-1, 0, 1)
            or q.kind not in s.KINDS[:3]
            or not q.group.startswith(s.TRAIN + "-")
        ):
            raise ValueError("Unexpected development group")
        signed[q.group].append(sign(q) * v)
        seen.add(key)
    if len(signed) != 24 or any(len(z) != 12 for z in signed.values()):
        raise ValueError("Incomplete vote panel")
    return [sign(q) * sum(signed[q.group]) / 12 for q in qs]


def signals(qs, raw, local):
    shared = projected(qs, raw)
    return {
        "raw": list(raw),
        "shared": shared,
        "local": projected(qs, local),
        "flipped": [
            (-v if int(q.group.split("-")[-1]) % 2 == 0 else v)
            for q, v in zip(qs, shared, strict=True)
        ],
    }


def target(qs, values, votes):
    import numpy as np

    if len(qs) != r.N or values.shape != (r.N, 4):
        raise ValueError("Expected only development scores")
    out = np.zeros((r.N + c.s.GUARDS, 4))
    for i, (q, v) in enumerate(zip(qs, votes, strict=True)):
        if not -1 <= v <= 1:
            raise ValueError("Invalid vote")
        yes, no = (VOCAB.index(k) for k in s.CODES[q.code])
        old = max(values[i, yes], values[i, no])
        out[i, yes] = old + min(0, STRENGTH * v) - values[i, yes]
        out[i, no] = old - max(0, STRENGTH * v) - values[i, no]
    return out


def states(path, n, repeat):
    import numpy as np

    width = g.WIDTH
    rows = np.memmap(
        path, mode="r", dtype="<f4", shape=(n + len(repeat), c.trace.stride(c.W) // 4)
    )
    return rows[:n, 52 * width : 53 * width].astype(float)


def duplicates(doc):
    if set(doc["files"]) != set(r.MODES) or set(doc["targets"]) != set(r.MODES):
        raise ValueError("Missing deployment")
    seen = {}
    same = []
    for m in r.MODES:
        first = seen.setdefault(doc["files"][m], m)
        if first != m:
            same.append((first, m))
    for left in r.MODES:
        for right in r.MODES:
            if (
                doc["targets"][left] == doc["targets"][right]
                and doc["files"][left] != doc["files"][right]
            ):
                raise ValueError("Identical objectives produced different files")
    return same


def checked(file=r.READY, verify=False):
    doc = j.c.load(file, config())
    duplicates(doc)
    for m, sha in doc["files"].items():
        path = r.model(m)
        if path.stat().st_size != r.model(c.BASE).stat().st_size or (
            verify and checksum(path) != sha
        ):
            raise ValueError("Changed gain file")
        a, b, rmse, guard, grad = doc["measure"][m]
        if (
            not all(v >= 0 and math.isfinite(v) for v in (a, b, rmse, guard, grad))
            or b > solver.BOUND + 1e-6
            or grad >= 1e-4
        ):
            raise ValueError("Invalid correction")
        changes = doc["effects"][m]
        if len(changes) != r.TOTAL - r.N or any(
            len(v) != 4 or not all(map(math.isfinite, v)) for v in changes
        ):
            raise ValueError("Invalid activation predictions")
    return doc


def run():
    import numpy as np

    import bit_tensors

    if r.READY.is_file():
        return checked(verify=True)
    cfg = config()
    gg = bit_tensors.library()
    source = r.model(c.BASE)
    t.a.verify(*r.deployment(c.BASE)[1:])
    base = r.checked(c.BASE, verify=True)
    c.checked(c.BASE, verify=True)
    qs = s.study()[s.TRAIN]
    teach = teacher.checked(s.TRAIN)
    teacher_votes = [response(q, v[1]) for q, v in zip(qs, teach["rows"], strict=True)]
    original = base["rows"][: r.N]
    vocab = dict(zip(TOKENS, VOCAB, strict=True))
    locals_ = [
        response(q, vocab.get(c.trace.winner(v), ""))
        for q, v in zip(qs, original, strict=True)
    ]
    values = np.array([[v[k] for k in r.HEADS] for v in original])
    weights = signals(qs, teacher_votes, locals_)
    codes = g.tab.matrix(gg, source, g.WIDTH)
    heads = gg.dequantize(
        codes.data.reshape(g.tab.VOCAB, -1)[list(TOKENS)], codes.tensor_type
    ).astype(float)
    gain, pos = g.gain(gg, source)
    all_states = states(r.marker(c.BASE).with_suffix(".bin"), r.TOTAL, r.REPEATS)
    guards = states(c.marker(c.BASE).with_suffix(".bin"), c.SIZE, c.REPEAT)[
        -c.s.GUARDS :
    ]
    x = np.vstack((all_states[: r.N], guards))
    design = (x[:, None, :] * heads[None, :, :]).reshape(-1, g.WIDTH)
    pairs = {m: target(qs, values, v) for m, v in weights.items()}
    fitted = {m: solver.solve(design, y.reshape(-1)) for m, y in pairs.items()}
    files, measure, effects = {}, {}, {}
    for m, (z, grad) in fitted.items():
        new = (gain * (1 + z)).astype("<f4")
        path = r.model(m)
        files[m] = g.export(source, path, pos, gain.tobytes(), new.tobytes())
        confirm, offset = g.gain(gg, path)
        if offset != pos or not np.array_equal(confirm, new):
            raise ValueError("Gain reload differs")
        d = confirm.astype(float) / gain - 1
        error = (x * d) @ heads.T - pairs[m]
        measure[m] = [
            float(np.linalg.norm(d)),
            float(np.abs(d).max()),
            float(np.sqrt(np.mean(error[: r.N] ** 2))),
            float(np.abs(error[r.N :]).max()),
            grad,
        ]
        effects[m] = ((all_states[r.N :] * d) @ heads.T).tolist()
        print("Verified form export", m, measure[m], flush=True)
    data = {
        "files": files,
        "targets": {m: digest(a.tolist()) for m, a in pairs.items()},
        "measure": measure,
        "effects": effects,
        "votes": {m: sum(abs(v) for v in z) for m, z in weights.items()},
    }
    j.c.save(r.READY, cfg, data, lambda f: checked(f, True))


def job():
    from campaign import Work

    return Work(
        "forms-fit-120b",
        r.READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--forms-fit"),
        (teacher.marker(s.TRAIN), r.marker(c.BASE), c.marker(c.BASE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
