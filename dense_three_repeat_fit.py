"""Replace two residual rows by classifiers over recurring activation patterns."""

import array
import math
import struct
import sys
from pathlib import Path

import dense_three_repeat_capture as cap
from binding_portable import checksum
from width_study import read

old = cap.previous
a = old.axes
d = a.depth
SCRIPT = Path(__file__)
ROOT = cap.ROOT / "fit"
BASE, EXACT, TEACHER, SHAM, NAME, DATE, RESET = ORDER = (
    "residual",
    "match",
    "teacher",
    "rotated",
    "move-name",
    "move-date",
    "rollback",
)
EDITS = ORDER[1:-1]
TRAINED = EDITS[:3]
INPUTS = 8
TAIL = 8 + 2 * (d.D + 1) * 4
SIZE = 2 * (INPUTS + 1) * 4
MIN_STD = 0.001


def marker(c):
    if c not in a.CUTS:
        raise ValueError("Unknown cut")
    return ROOT / (c + ".json")


def head(c, m):
    if m not in ORDER:
        raise ValueError("Unknown intervention")
    if m in (BASE, RESET):
        return old.head(c, old.LABEL)
    return ROOT / (c + "-" + m + ".head")


def config(c):
    old.checked(c)
    return {
        "script": checksum(SCRIPT),
        "source": checksum(cap.SCRIPT),
        "previous": read(old.marker(c))["digest"],
        "weights": checksum(head(c, BASE)),
        "samples": read(cap.marker(c))["digest"],
        "targets": read(a.coach.SOFT)["digest"],
        "solver": checksum(a.SCRIPT),
        "std": MIN_STD,
        "ridge": a.RIDGE,
        "runners": [cap.runner.native(k).built() for k in cap.runner.KINDS],
    }


def learn(x, y):
    import numpy as np

    if (
        x.shape != (len(y), 16)
        or y.shape != (len(x), 7)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Unpaired training sample")
    rows = []
    for k in range(2):
        xx = x[:, 8 * k : 8 * k + 8]
        yy = y[:, [k, 3 + k, 5 + k]]
        mu = xx.mean(axis=0)
        scale = np.maximum(xx.std(axis=0), MIN_STD)
        z = (xx - mu) / scale
        gram = z.T @ z + a.RIDGE * np.eye(INPUTS)
        w = np.linalg.solve(gram, z.T @ (yy - yy.mean(axis=0)))
        unscaled = w / scale[:, None]
        affine = np.vstack((unscaled, yy.mean(axis=0) - mu @ unscaled)).T.astype("<f4")
        direct = z @ w + yy.mean(axis=0)
        if not np.allclose(direct, a.project(xx, affine), rtol=1e-4, atol=5e-5):
            raise ValueError("Invalid folded map")
        rows.append(affine)
    return dict(zip(TRAINED, np.stack(rows, axis=1), strict=True))


def install(before, rows):
    if (
        len(before) != 957492
        or struct.unpack_from("<i", before, old.POLICY) != (7,)
        or struct.unpack_from("<ii", before, len(before) - TAIL) != tuple(old.SITES)
        or set(rows) != set(TRAINED)
        or any(len(v) != SIZE for v in rows.values())
    ):
        raise ValueError("Invalid compact source")

    def pack(code, v):
        return (
            before[: old.POLICY]
            + struct.pack("<i", code)
            + before[old.POLICY + 4 : -TAIL]
            + v
        )

    result = {k: pack(10, v) for k, v in rows.items()}
    result[NAME] = pack(11, rows[EXACT])
    result[DATE] = pack(12, rows[EXACT])
    if len(set(result.values())) != len(EDITS):
        raise ValueError("Duplicate fitted weights")
    return result


def checked(c, file=None):
    doc = a.STORE.load(file or marker(c), config(c))
    raw = {m: head(c, m).read_bytes() for m in EDITS}
    weights = {m: raw[m][-SIZE:] for m in TRAINED}
    if (
        set(doc["rows"]) != set(TRAINED)
        or doc["files"] != {m: checksum(head(c, m)) for m in EDITS}
        or raw != install(head(c, BASE).read_bytes(), weights)
        or any(
            not all(map(math.isfinite, array.array("f", v))) for v in weights.values()
        )
    ):
        raise ValueError("Unverified deployment")
    for v in doc["rows"].values():
        if len(v["axes"]) != 2 or len(v["actions"]) != 2:
            raise ValueError("Unmatched conditions")
        for r in v["axes"]:
            a.ensure_bounds(r, [768, 384, 384])
        for r in v["actions"]:
            a.ensure_bounds(r, [192, 96, 96, 384, 288, 288, 48, 384, 384])
            if sum(r[:3]) != r[3]:
                raise ValueError("Incorrect role total")
    for r in doc["pointers"]:
        a.ensure_bounds(r, [384, 192])
    if len(doc["pointers"]) != 2:
        raise ValueError("Missing order")
    return doc


def locations(states):
    # These alignments use paired histories only for post-fit diagnostics.
    from tokenizers import Tokenizer

    source = d.panel.data.d.c.s
    tok = Tokenizer.from_file(str(source.tokenizer_path() / "tokenizer.json"))
    cases = d.panel.exam()

    def answer_tokens(i, k):
        pos = (i // 8) * 8 + 4 * k
        answer = cases[pos]["gold"]
        key = "WEB" if k else "FACT"
        # The space after WEB is its own token. The learned date pointer
        # supplies the seven tokens of YYYY-MM starting at the first digit.
        prefix = source.WORDS[key] + (
            tok.encode(" ", add_special_tokens=False).ids if k else []
        )
        tokens = tok.encode(" " + answer, add_special_tokens=False).ids
        if (
            not answer.startswith(key + " ")
            or tokens[: len(prefix)] != prefix
            or len(tokens) - len(prefix) != (7 if k else 2)
        ):
            raise ValueError("Unexpected gold argument length")
        return tokens[len(prefix) :]

    rows = []
    for block in (states[d.TRAIN + d.HELD :], states[d.TRAIN : d.TRAIN + d.HELD]):
        rows.append([0, 0])
        second = len(rows) == 2
        prompts = (
            d.inputs()[d.TRAIN : d.TRAIN + d.HELD] if second else d.inputs()[-d.HELD :]
        )
        for i, (sample, q) in enumerate(zip(block, prompts, strict=True)):
            u = q[2:]
            name, month = map(int, sample[16:])
            # The two opening query selectors already copy at these positions.
            # Compare the copied name to the actual two token answer for the
            # counterfactual with no requested card, and the date similarly.
            for k, (idx, width) in enumerate(((name, 2), (month, 7))):
                if k and not i & 4:
                    continue
                gold = answer_tokens(i, k)
                rows[-1][k] += int(u[idx : idx + width] == gold)
    return rows


def fit(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    raw = np.fromfile(cap.checked(c), dtype="<f4", count=d.N * 18).reshape(d.N, 18)
    x = raw[:, :16].astype(float)
    logs = np.asarray([r[2:] for r in a.coach.checked(True)])
    trained = learn(x[: d.TRAIN], a.targets(logs))
    parent = head(c, BASE).read_bytes()
    payload = install(
        parent, {m: v.astype("<f4").tobytes() for m, v in trained.items()}
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    for m, v in payload.items():
        head(c, m).write_bytes(v)
    rows = {}
    for m in TRAINED:
        coefficients = np.frombuffer(
            head(c, m).read_bytes()[-SIZE:], dtype="<f4"
        ).reshape(2, 9)
        preds = np.column_stack(
            [
                a.project(x[d.TRAIN :, 8 * k : 8 * k + 8], coefficients[[k]])[:, 0]
                for k in range(2)
            ]
        )
        rows[m] = {
            "axes": [a.metric(preds[:, k], k) for k in range(2)],
            "actions": a.evaluate(preds),
        }
        print("Verified held signs and actions", c, m, rows[m], flush=True)
    doc = {
        "rows": rows,
        "files": {m: checksum(head(c, m)) for m in EDITS},
        "pointers": locations(raw),
    }
    if cfg != config(c):
        raise ValueError("Changed input")
    a.STORE.save(marker(c), cfg, doc, lambda f: checked(c, f))


def job(c):
    from campaign import Work

    return Work(
        "repeat-vector-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--repeat-fit", c),
        (cap.marker(c), a.coach.SOFT, cap.runner.native(cap.runner.TOOLS).BUILD),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit(sys.argv[1])
