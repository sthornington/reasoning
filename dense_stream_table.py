"""Measure the effect of omitting residual coordinates only at the tied table."""

from pathlib import Path

import dense_evidence_capture as vocab
import dense_stream_path as path
from binding_portable import checksum
from followups import row
from width_study import read

p, c = path.p, path.c
ROOT = path.ROOT / "readout"
DONE = ROOT / "parent.json"
VOCAB = 131072
BLOCK = 2048
ACTIONS = {"YES": vocab.YES, "NO": vocab.NO, "FACT": vocab.FACT, "WEB": vocab.WEB}
MODES = ("full", *(str(i) for i in range(12)))
PAIRS = ((0, 2), (0, 4), (3, 6), (7, 5))
START = "**What if the only missing weights were at the final readout?**"


def config():
    return {
        "driver": checksum(Path(__file__)),
        "source": c.setup(),
        "trace": read(c.SEEN)["digest"],
        "vocabulary": ACTIONS,
        "tap": checksum(Path(path.__file__)),
        "selection": read(p.DONE)["digest"],
        "modes": list(MODES),
    }


def labels():
    from collections import Counter

    out = []
    for (_, commands), n in zip(c.d.examples(), (128, 64), strict=True):
        names = [x["gold"].split()[0] for x in commands]
        if Counter(names) != {k: n // 4 for k in ACTIONS}:
            raise ValueError("Unbalanced source")
        ids = [ACTIONS[k] for k in names]
        if any(ids[i + a] == ids[i + b] for i in range(0, n, 8) for a, b in PAIRS):
            raise ValueError("Expected changed actions")
        out.append(ids)
    return out


def stats(ref, current, gold):
    n = len(gold)
    if n not in (64, 128) or len(ref) != len(current) or len(ref) != 4 * n:
        raise ValueError("Unpaired groups")
    changes = [int(x != y) for x, y in zip(ref, current, strict=True)]
    old = {i for i, v in enumerate(gold) if ref[3 * n + i] == v}
    new = {i for i, v in enumerate(gold) if current[3 * n + i] == v}
    return [
        *(sum(changes[i : i + n]) for i in range(0, 4 * n, n)),
        len(new),
        len(old - new),
        len(new - old),
        sum(set(range(i, i + 8)) <= new for i in range(0, n, 8)),
        sum(i + a in new and i + b in new for i in range(0, n, 8) for a, b in PAIRS),
    ]


def matrix(gg, model, width):
    q = gg.GGUFReader(str(model))
    tables = {t.name: t for t in q.tensors}
    t = tables["token_embd.weight"]
    if (
        "output.weight" in tables
        or tuple(t.shape) != (width, VOCAB, 1, 1)
        or t.tensor_type != gg.GGMLQuantizationType.Q3_K
    ):
        raise ValueError("Expected tied Q3_K vocabulary")
    return t


def rows(gg, t, start, width):
    import numpy as np

    if start not in range(0, VOCAB, BLOCK):
        raise ValueError("Bad token chunk")
    codes = t.data.reshape(VOCAB, -1)[start : start + BLOCK]
    w = gg.dequantize(codes, t.tensor_type).astype(float)
    if w.shape != (BLOCK, width) or not np.isfinite(w).all():
        raise ValueError("Truncated token table")
    return w


def final(file, n, stride, width):
    import numpy as np

    if file.stat().st_size != n * stride:
        raise ValueError("Changed trace extent")
    raw = np.memmap(file, mode="r", dtype="<f4", shape=(n, stride // 4))
    z = raw[:, 52 * width : 53 * width].astype(float)
    actual = np.array([path.winner(v) for v in raw[:, -4:]], dtype=int)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite projection input")
    return z, actual


class Winners:
    def __init__(self, n, modes):
        import numpy as np

        self.low = dict.fromkeys(modes, 0)
        self.score = {a: np.full(n, -np.inf) for a in self.low}
        self.ids = {a: np.full(n, -1, dtype=int) for a in self.low}

    def add(self, key, start, scores):
        import numpy as np

        best = self.score[key]
        if (
            self.low[key] != start
            or scores.ndim != 2
            or len(scores) != len(best)
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Unordered or invalid logits")
        loc = np.argmax(scores, axis=1)
        maximum = scores[np.arange(len(best)), loc]
        mask = maximum > best
        best[mask] = maximum[mask]
        self.ids[key][mask] = start + loc[mask]
        self.low[key] += scores.shape[1]

    def finish(self, vocab=VOCAB):
        if set(self.low.values()) != {vocab}:
            raise ValueError("Incomplete vocabulary")
        return {k: v.tolist() for k, v in self.ids.items()}


def split_columns(x, w):
    import numpy as np

    if x.shape[1] != p.FULL or w.shape[1] != p.FULL:
        raise ValueError("Width changed")
    # Each 256-column product is used twice, including in the reference.
    terms = [
        a @ b.T for a, b in zip(np.split(x, 12, 1), np.split(w, 12, 1), strict=True)
    ]
    total = sum(terms)
    return total, terms


def validate(data, n, modes):
    if set(data) != set(modes) or any(
        len(v) != n or any(type(z) != int or not 0 <= z < VOCAB for z in v)
        for v in data.values()
    ):
        raise ValueError("Unknown or missing vocabulary winners")


def summarize(data):

    validate(data, path.N, (*MODES, "runtime"))
    actual = data["full"]
    out = {}
    for role, sl, gold in zip(
        ("fit", "check"), (slice(0, 512), slice(512, 768)), labels(), strict=True
    ):
        out[role] = {key: stats(actual[sl], v[sl], gold) for key, v in data.items()}
    return out


def checked(file=DONE):
    data = c.load(file, config())
    if data["summary"] != summarize(data["ids"]):
        raise ValueError("Readout outcomes changed")
    return data


def run():
    import numpy as np

    import bit_tensors

    if DONE.exists():
        return checked()
    cfg = config()
    c.checked()
    c.verify_source()
    c.d.inputs()
    labels()
    gg = bit_tensors.library()
    t = matrix(gg, c.BASE, p.FULL)
    x, actual = final(c.BINARY, path.N, c.trace.STRIDE, p.FULL)
    winners = Winners(len(x), MODES)
    for start in range(0, VOCAB, BLOCK):
        w = rows(gg, t, start, p.FULL)
        full, parts = split_columns(x, w)
        if not np.allclose(full[::128], x[::128] @ w.T, atol=1e-9, rtol=1e-10):
            raise ValueError("Grouped logits differ")
        winners.add("full", start, full)
        for j, part in enumerate(parts):
            winners.add(str(j), start, full - part)
        if not start % 16384:
            print("Verified vocabulary through", start + BLOCK, flush=True)
    ids = {**winners.finish(), "runtime": actual.tolist()}
    out = summarize(ids)
    if config() != cfg:
        raise ValueError("Changed input")
    ROOT.mkdir(exist_ok=True, parents=True)
    c.save(DONE, cfg, {"ids": ids, "summary": out}, checked)
    print("Verified intact and missing-column readouts", flush=True)


def report():
    if not DONE.exists():
        return []
    summary = checked()["summary"]
    rows = []
    for split in ("fit", "check"):
        for k in ("full", "runtime", *MODES[1:]):
            rows.append(row(split, k, *summary[split][k]))
    return [
        START
        + " [Remove each group of 256 columns only from the last read](ACTIVATIONS.md#how-much-of-the-damage-happens-at-the-final-vocabulary-projection). The first four counts give changes of vocabulary winner from the intact double precision readout. Runtime uses the actual intact model. Each group has 128 fitting histories and 64 check histories. The final columns measure expected first actions on supplied histories. Lost and Gained compare with the intact readout. Eight requires all eight histories for a question. Both requires both correct actions on a matched change.",
        "",
        "| Split | Removed group | Prompt | Half | End | Tool | Correct | Lost | Gained | Eight | Both |",
        "|---|---|" + "---:|" * 9,
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    yield Work(
        "stream-table-parent",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--stream-table"),
        (p.DONE, c.SEEN, c.d.FIT),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
