"""Fit compact pointers to the requested catalog identifier and observed value."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_subject_local as local
import dense_three_verdict_trace as trace
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
cap = local.cap
panel = cap.d.panel
f = local.f
ROOT = cap.ROOT / "spans"
BEFORE, AFTER, FULL, ONLY, WRONG = ARMS = ("before", "after", "full", "local", "wrong")
WINDOW, N, TRAIN = 22, 60, 768
REF = "original"


def marker(c):
    if c not in f.CUTS:
        raise ValueError("Wrong deployment")
    return ROOT / (c + ".json")


def path(c, a):
    if a not in ARMS:
        raise ValueError("Unknown field fit")
    return ROOT / (c + "-" + a + ".f32")


def config(c):
    return {
        "script": checksum(SCRIPT),
        "capture": read(cap.marker(c))["digest"],
        "trace": read(trace.marker(c))["digest"],
        "inputs": cap.config(c),
        "panel": local.s.panel.config(),
        "training": panel.config(),
        "ridge": f.RIDGE,
    }


def labels(enc, q, x, answer):
    ask = q["user"].splitlines()[0]
    verdict, card, value = answer.split()
    cutoff = ask[-4:-1]
    if verdict not in ("YES", "NO") or not ask.endswith("?"):
        raise ValueError("Unexpected decision task")
    specs = ((" card ", card, ""), (" ", cutoff, "?\n"), (" ", value, ". Event"))
    out = []
    for a, b, d in specs:
        cue = enc(a + b + d)
        hits = [i for i in range(len(x)) if x[i : i + len(cue)] == cue]
        if len(hits) != 1:
            raise ValueError("Nonunique evidence field")
        pos = hits[0] + len(enc(a))
        if len(enc(b)) != 3 or x[pos : pos + 3] != enc(b):
            raise ValueError("Changed numeric span")
        out.append(pos)
    prefix = enc(" card ")
    cards = [i + len(prefix) for i in range(len(x)) if x[i : i + len(prefix)] == prefix]
    if len(cards) != 2 or out[0] not in cards or len(set(out)) != 3:
        raise ValueError("Missing second card")
    cards.remove(out[0])
    return [*out, cards[0]]


def targets():
    import numpy as np
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(panel.data.d.c.s.tokenizer_path() / "tokenizer.json"))

    @cache
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    qs = [
        panel.questions(panel.checked()["names"])
        + panel.exam()
        + panel.data.questions(panel.data.checked()["names"]),
        local.s.panel.exam(),
    ]
    y = []
    for (a, i), x in zip(cap.selected(), cap.inputs(), strict=True):
        y.append(labels(enc, qs[a][i], x[2:], qs[a][i // 8 * 8 + 6]["gold"]))
    y = np.asarray(y)
    changed = y[TRAIN : TRAIN + 384] != y[TRAIN + 384 :]
    if y.shape != (1536, 4) or not (changed == [True, False, False, True]).all():
        raise ValueError("Changed measurement or stationary card")
    return y


def features(local_rows, contacts, lengths):
    import numpy as np

    n, width, d = local_rows.shape
    if d != 28 or contacts.shape != (n, width, 4) or not (lengths <= width).all():
        raise ValueError("Unpaired local and contact states")
    if (local_rows[np.arange(width)[None, :] >= lengths[:, None]] != 0).any():
        raise ValueError("Nonzero activation padding")
    before = np.pad(local_rows[:, :-1], ((0, 0), (1, 0), (0, 0)))
    after = np.pad(local_rows[:, 3:], ((0, 0), (0, 3), (0, 0)))
    left, right = contacts[:, :-1, ::2], contacts[:, 1:, 1::2]
    score = np.concatenate(((left + right) * 0.5, np.minimum(left, right)), axis=2)
    score = np.pad(np.maximum(score, 0), ((0, 0), (WINDOW, 0), (0, 0)))
    pool = np.lib.stride_tricks.sliding_window_view(score, WINDOW - 1, axis=1)[
        :, :width
    ].max(axis=-1)
    return np.concatenate((before, after, pool), axis=2)


def optimize(x, lengths, y):
    import numpy as np
    from scipy.optimize import minimize

    if (
        len(x) != TRAIN
        or y.shape != (TRAIN, 4)
        or lengths.shape != (TRAIN,)
        or (y < 0).any()
        or (y + 3 > lengths[:, None]).any()
    ):
        raise ValueError("Expected only complete training records")
    n = int(lengths.max())
    mask = np.arange(n)[None, :] < lengths[:, None]
    idx = np.arange(TRAIN)
    data = x[:, :n].astype(float)
    scale = np.maximum(np.std(data[mask], axis=0), 0.001)
    flat = data.reshape(-1, N) / scale
    out = {}
    for arm in ARMS:
        cols = np.arange(N)
        if arm == BEFORE:
            cols = cols[(cols < 28) | (cols >= 56)]
        elif arm == AFTER:
            cols = cols[28:]
        elif arm == ONLY:
            cols = cols[:56]
        mat = np.ascontiguousarray(flat[:, cols])
        weights = np.zeros((2, N), dtype="<f4")
        for slot, col in enumerate((3, 1) if arm == WRONG else (0, 2)):
            target = y[:, col]

            def loss(w, target=target, mat=mat):
                scores = (mat @ w).reshape(mask.shape)
                scores[~mask] = -np.inf
                scores -= scores.max(axis=1, keepdims=True)
                p = np.exp(scores)
                sums = p.sum(axis=1)
                err = (np.log(sums) - scores[idx, target]).mean()
                p /= sums[:, None]
                p[idx, target] -= 1
                return err + 0.5 * f.RIDGE * (
                    w @ w
                ), mat.T @ p.ravel() / TRAIN + f.RIDGE * w

            result = minimize(
                loss,
                np.zeros(len(cols)),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 500, "ftol": 1e-10, "gtol": 1e-7},
            )
            if not result.success or not np.isfinite(result.x).all():
                raise ValueError("Unstable fit")
            weights[slot, cols] = result.x / scale[cols]
        out[arm] = weights
        print("Fitted two fields", arm, flush=True)
    return out


def count(actual, y):

    if actual.shape != (len(y), 2) or y.shape != (len(y), 4):
        raise ValueError("Unpaired selections")
    good = actual == y[:, [0, 2]]
    return [
        int(col.sum())
        for col in (
            good[:, 0],
            good[:, 1],
            good.all(axis=1),
            actual[:, 0] == y[:, 3],
            actual[:, 1] == y[:, 1],
        )
    ]


def results(pred, y):
    n = len(y) // 2
    if pred.shape != (768, 2) or y.shape != (768, 4):
        raise ValueError("Wrong paired layouts")
    out = []
    for j in (0, n // 2):
        a = slice(j, j + n // 2)
        b = slice(n + j, n + j + n // 2)
        old = pred[a] == y[a][:, [0, 2]]
        moved = pred[b] == y[b][:, [0, 2]]
        both = old & moved
        out.append(
            [
                *count(pred[a], y[a]),
                *count(pred[b], y[b]),
                int(both[:, 0].sum()),
                int(both[:, 1].sum()),
                int(both.all(axis=1).sum()),
            ]
        )
    return out


def reference(c, y):
    import numpy as np

    records = list(trace.records(c))
    ids = [i for i in range(768) if i & 4]
    qs = local.s.panel.source()
    v = [records[i][0][0] for i in ids]
    pred = np.asarray([[r[4], r[8]] for r in v])
    cutoff = np.asarray([r[7] for r in v])
    valid = np.asarray([bool(i & 2) for i in ids])
    sign = np.asarray(
        [
            (i & 2) != 0
            and r[2] == (57445 if qs[i]["gold"].startswith("YES ") else 14089)
            for r, i in zip(v, ids, strict=True)
        ]
    )
    out = []
    for sel in (np.arange(384) < 192, np.arange(384) >= 192, valid, sign):
        out.append(
            [
                int(sel.sum()),
                int((cutoff[sel] == y[sel, 1]).sum()),
                *count(pred[sel], y[sel]),
            ]
        )
    return out


def checked(c, file=None):
    doc = f.STORE.load(file or marker(c), config(c))
    if set(doc["scores"]) != set(ARMS) or doc["files"] != {
        a: checksum(path(c, a)) for a in ARMS
    }:
        raise ValueError("Changed learned rows")
    if len(doc[REF]) != 4 or [r[0] for r in doc[REF][:3]] != [192] * 3:
        raise ValueError("Missing reference groups")
    for r in doc[REF]:
        f.prior.a.ensure_bounds(r, [192] + [r[0]] * 6)
        if r[4] > min(r[2:4]) or r[2] + r[5] > r[0] or r[3] + r[6] > r[0]:
            raise ValueError("Invalid reference counts")
    for a, rows in doc["scores"].items():
        w = struct.unpack("<120f", path(c, a).read_bytes())
        if not all(map(math.isfinite, w)) or len(rows) != 2:
            raise ValueError("Wrong model or panel")
        for b in (0, N):
            if (
                (a == BEFORE and any(w[b + 28 : b + 56]))
                or (a == AFTER and any(w[b : b + 28]))
                or (a == ONLY and any(w[b + 56 : b + 60]))
            ):
                raise ValueError("Changed feature support")
        for r in rows:
            f.prior.a.ensure_bounds(r, [192] * 13)
            for j in (0, 5):
                k, v, b, other, cut = r[j : j + 5]
                if b > min(k, v) or k + other > 192 or v + cut > 192:
                    raise ValueError("Invalid evidence counts")
            if (
                r[10] > min(r[0], r[5])
                or r[11] > min(r[1], r[6])
                or r[12] > min(r[2], r[7], r[10], r[11])
            ):
                raise ValueError("Bad layout intersection")
    return doc


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    raw = np.fromfile(
        cap.checked(c), dtype="<f4", count=cap.N * (cap.SIZE // 4)
    ).reshape(cap.N, -1)
    lengths = np.asarray([len(x) - 2 for x in cap.inputs()])
    loc = raw[:, cap.cap.SIZE // 4 :].reshape(cap.N, 512, 28)
    contacts = raw[:, 18 : cap.cap.SIZE // 4].reshape(cap.N, 512, 4)
    y = targets()
    u = features(loc, contacts, lengths)
    weights = optimize(u[:TRAIN], lengths[:TRAIN], y[:TRAIN])
    ROOT.mkdir(parents=True, exist_ok=True)
    doc = {
        "files": {},
        "scores": {},
        "predictions": {},
        REF: reference(c, y[TRAIN : TRAIN + 384]),
    }
    for a, w in weights.items():
        p = path(c, a)
        p.write_bytes(w.tobytes())
        doc["files"][a] = checksum(p)
        saved = np.fromfile(p, dtype="<f4").reshape(2, N)
        scores = u[TRAIN:].astype(float) @ saved.T
        scores[np.arange(512)[None, :] >= lengths[TRAIN:, None]] = -np.inf
        chosen = scores.argmax(axis=1)
        doc["scores"][a] = results(chosen, y[TRAIN:])
        doc["predictions"][a] = digest(chosen.tolist())
        print("Verified locations", a, doc["scores"][a], flush=True)
    if cfg != config(c):
        raise ValueError("Changed study inputs")
    f.STORE.save(marker(c), cfg, doc, lambda file: checked(c, file))


def job(c):
    from campaign import Work

    return Work(
        "decision-span-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--decision-span", c),
        (cap.marker(c), trace.marker(c)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
