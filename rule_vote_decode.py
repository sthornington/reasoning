"""Read out a binary comparison without fitting or selecting on transfer prompts."""

import os
import subprocess
import sys

import rule_vote_port_inputs as compact
import rule_vote_position as pos
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

tr = compact.tr
f, v, u = pos.f, pos.v, pos.u
ROOT = pos.ROOT / "decode"
TRAIN = ROOT / "discovery.json"
DONE = ROOT / "transfer.json"
WIDTHS = ("low", "compact")
PENALTY = 0.001


def train_cfg():
    return {
        "version": 1,
        "teacher": read(u.fin.marker("teacher", "deliberating"))["digest"],
        "wide": read(tr.DONE)["trace"],
        "compact": read(compact.DONE)["hashes"][1],
        "rows": digest(compact.rows()[:216]),
        "ridge": PENALTY,
        "n": 216,
    }


def training(width):
    import numpy as np

    src = {"low": tr.TRACE, "compact": compact.RESIDUAL}[width]
    return np.memmap(src, mode="r", dtype="<f4", shape=(216, tr.STRIDE // 4))[
        :, : 52 * 3072
    ].reshape(216, 52, 3072)


def labels():
    import numpy as np

    teacher = u.fin.checked("teacher", "deliberating")[0][0]["Replies"]
    if not set(range(216)) <= teacher:
        raise ValueError("Inadequate teacher")
    return np.array(
        [1.0 if y == v.YES else -1.0 for _, _, x, y in compact.rows()[:216]]
    )


def score(scores, y):
    import numpy as np

    if len(y) % 18 or len(scores) != len(y) or not np.isfinite(scores).all():
        raise ValueError("Incomplete block")
    hit = ((scores > 0) == (y > 0)).reshape(-1, 3, 3)
    return [
        int(sum(hit[:, :, [0, i]].all(axis=(1, 2)).sum() for i in (1, 2))),
        int(hit.all(axis=(1, 2)).sum()),
        int(hit.sum()),
    ]


def kernel_fit(gram, y, indices, test):
    import numpy as np

    raw = gram[np.ix_(indices, indices)]
    avg = raw.mean(axis=0)
    centered = raw - avg[None, :] - avg[:, None] + avg.mean()
    penalty = PENALTY * centered.trace() / len(indices)
    if not penalty > 0:
        raise ValueError("Constant representation")
    centered.flat[:: len(indices) + 1] += penalty
    fit = y[indices]
    coeff = np.linalg.solve(centered, fit - fit.mean())
    cross = gram[np.ix_(test, indices)]
    return (
        cross - cross.mean(axis=1, keepdims=True) - avg[None, :] + avg.mean()
    ) @ coeff + fit.mean()


def leave_one(x, y):
    import numpy as np

    if len(y) != 216 or x.shape[0] != len(y):
        raise ValueError("Unexpected discovery panel")
    gram = x @ x.T
    rows = np.arange(len(y))
    result = np.zeros_like(y, dtype="d")
    for j in range(12):
        test = rows // 18 == j
        result[test] = kernel_fit(gram, y, rows[~test], rows[test])
    return result


def choose(ranking):
    if len(ranking) != 52 or any(
        len(x) != 3 or not (0 <= x[0] <= 48 and 0 <= x[1] <= 24 and 0 <= x[2] <= 216)
        for x in ranking
    ):
        raise ValueError("Missing or invalid scores")
    return max(range(52), key=lambda i: (*ranking[i], -i))


def checked_train(file=None):
    doc = read(file or TRAIN)
    data = doc["data"]
    if (
        doc["config"] != train_cfg()
        or digest(data) != doc["digest"]
        or set(data) != set(WIDTHS)
    ):
        raise ValueError("Different selection")
    for w in WIDTHS:
        if data[w]["site"] != choose(data[w]["ranking"]):
            raise ValueError("Changed site")
    return data


def select():
    tr.checked()
    compact.checked()
    cfg = train_cfg()
    y = labels()
    data = {}
    for width in WIDTHS:
        states = training(width)
        ranking = [score(leave_one(states[:, i].astype("d"), y), y) for i in range(52)]
        site = choose(ranking)
        data[width] = {"site": site, "ranking": ranking}
        print(width, site, ranking[site], "final", ranking[-1], flush=True)
    tmp = TRAIN.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked_train(tmp)
    tmp.replace(TRAIN)


def fit(x, y):
    import numpy as np

    avg = x.mean(axis=0)
    z = x - avg
    gram = z @ z.T
    gram.flat[:: len(y) + 1] += PENALTY * gram.trace() / len(y)
    direction = z.T @ np.linalg.solve(gram, y - y.mean())
    return avg, direction, y.mean()


def project(x, y, other, queries):
    import numpy as np

    mean, d, bias = fit(x, y)
    source_sd = np.std((x - mean) @ d)
    target_mean = other.mean(axis=0)
    target_sd = np.std((other - target_mean) @ d)
    if not min(source_sd, target_sd) > 0:
        raise ValueError("Degenerate readout")
    return (queries - target_mean) @ d * (source_sd / target_sd) + bias


def files(width):
    return {"low": (v.BASE, v.ADAPTER), "compact": (compact.BASE, compact.ADAPTER)}[
        width
    ]


def marker(width):
    files(width)
    return ROOT / (width + ".json")


def trace(width):
    return marker(width).with_suffix(".bin")


def jobs():
    from campaign import Work

    yield Work(
        "vote-decode-select",
        TRAIN,
        ("./torch-run", "rule_vote_decode.py", "select"),
        (compact.DONE, tr.DONE, u.fin.marker("teacher", "deliberating")),
    )
    for width in WIDTHS:
        yield Work(
            "vote-decode-" + width,
            marker(width),
            (*pos.job().command[:-1], "rule_vote_decode.py", width),
            (TRAIN, pos.IDS, pos.DONE),
        )
    yield Work(
        "vote-decode-score",
        DONE,
        ("./torch-run", "rule_vote_decode.py", "score"),
        tuple(marker(w) for w in WIDTHS),
    )


def setup(width):
    if tr.SRC.read_text() != tr.source() or tr.gpu.SRC.read_text() != tr.gpu.source():
        raise ValueError("Probe source changed")
    identity = (
        read(compact.DONE)["config"] if width == "compact" else tr.gpu.config("parent")
    )
    return {
        "width": width,
        "training": read(TRAIN)["digest"],
        "source": checksum(tr.SRC),
        "trace": checksum(tr.EXE),
        "control": checksum(tr.gpu.EXE),
        "queries": digest(pos.inputs()),
        "model": identity["model"],
        "adapter": identity["adapter"],
    }


def verify(width):
    ref = marker(width).with_suffix(".control")
    if (
        ref.stat().st_size != pos.N * f.CAPTURE.size
        or trace(width).stat().st_size != pos.N * tr.STRIDE
    ):
        raise ValueError("Truncated transfer trace")
    with ref.open("rb") as a, trace(width).open("rb") as b:
        for i in range(pos.N):
            z = a.read(f.CAPTURE.size)
            b.seek((i + 1) * tr.STRIDE - f.CAPTURE.size)
            if b.read(f.CAPTURE.size) != z:
                raise ValueError("Residual tap changed output")
            f.winner(f.CAPTURE.unpack(z)[-4:])
    return [checksum(ref), checksum(trace(width))]


def checked_capture(width, file=None):
    doc = read(file or marker(width))
    if doc["config"] != setup(width) or doc["hashes"] != verify(width):
        raise ValueError("Changed transfer panel")
    return doc


def capture(width):
    checked_train()
    model, adapter = files(width)
    cfg = setup(width)

    def identity():
        if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Wrong width")

    identity()
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    queries = pos.inputs()
    lines = [str(len(queries)), *(" ".join(map(str, [len(x), *x])) for x, _ in queries)]
    for binary, path in (
        (tr.gpu.EXE, marker(width).with_suffix(".control")),
        (tr.EXE, trace(width)),
    ):
        log = path.with_suffix(path.suffix + ".log")
        with log.open("wb") as out:
            subprocess.run(
                [str(binary), str(model), str(adapter), str(path), str(v.THREADS)],
                input="\n".join(lines) + "\n",
                text=True,
                stderr=out,
                env=env,
                check=True,
            )
        if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
            raise ValueError("Incomplete offload")
    identity()
    tmp = marker(width).with_suffix(".pending")
    write(tmp, {"config": cfg, "hashes": verify(width)})
    checked_capture(width, tmp)
    tmp.replace(marker(width))
    print("Repeated all", pos.N, "outputs", width)


def summary(winners):
    gold = [y for _, y in pos.inputs()]
    if len(winners) != pos.N or not all(
        type(i) is int and 0 <= i < 131072 for i in winners
    ):
        raise ValueError("Bad token count or class")
    correct = {i for i, (y, z) in enumerate(zip(gold, winners, strict=True)) if y == z}
    result = {"All": correct}
    for j, name in enumerate(("Wave", "Quake", "Wind")):
        result[name] = {i for i in correct if i % 36 // 12 == j}
        for k, op in enumerate(("Twelve", "Below", "Less than", "Strictly under")):
            subset = range(4) if k == 0 else (0, k)
            result[name + " " + op] = {
                i
                for i in range(24)
                if all(
                    36 * i + 12 * j + 4 * d + r in correct
                    for d in range(3)
                    for r in subset
                )
            }
    return result


METHODS = ("answer", "selected", "final", "other width")


def checked(file=None):
    doc = read(file or DONE)
    chosen = checked_train()
    if (
        doc["fit"] != digest(chosen)
        or doc["inputs"] != [digest(read(marker(w))) for w in WIDTHS]
        or doc["digest"] != digest(doc["data"])
        or set(doc["data"]) != set(WIDTHS)
    ):
        raise ValueError("Invalid transfer result")
    for arms in doc["data"].values():
        if set(arms) != set(METHODS):
            raise ValueError("Missing comparator")
        for arm, winners in arms.items():
            if arm != "answer" and not set(winners) <= {v.YES, v.NO}:
                raise ValueError("Unexpected binary token")
            summary(winners)
    return doc["data"]


def evaluate():
    import numpy as np

    tr.checked()
    compact.checked()
    chosen = checked_train()
    y = labels()
    result = {}
    for width, other in zip(WIDTHS, reversed(WIDTHS), strict=True):
        checked_capture(width)
        states = np.memmap(
            trace(width), dtype="<f4", mode="r", shape=(pos.N, tr.STRIDE // 4)
        )
        outputs = {"answer": [f.winner(x.tolist()) for x in states[:, -4:]]}
        for name, source, site in (
            ("selected", width, chosen[width]["site"]),
            ("final", width, 51),
            ("other width", other, chosen[other]["site"]),
        ):
            target = training(width)[:, site].astype("d")
            src = target if source == width else training(source)[:, site].astype("d")
            query = states[:, site * 3072 : (site + 1) * 3072].astype("d")
            scores = project(src, y, target, query)
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite probe")
            outputs[name] = np.where(scores > 0, v.YES, v.NO).tolist()
        result[width] = outputs
        for arm, out in outputs.items():
            print(width, arm, {k: len(g) for k, g in summary(out).items()})
    tmp = DONE.with_suffix(".pending")
    write(
        tmp,
        {
            "fit": digest(chosen),
            "inputs": [digest(read(marker(w))) for w in WIDTHS],
            "digest": digest(result),
            "data": result,
        },
    )
    checked(tmp)
    tmp.replace(DONE)


def label(site):
    return ("Feed-forward" if site % 2 else "Attention") + " " + str(site // 2)


def threshold(samples):
    """Maximize hits with one YES-minus-NO cutoff. Break ties toward zero."""
    import itertools
    import math

    if not samples or any(
        not math.isfinite(x) or type(y) is not bool for x, y in samples
    ):
        raise ValueError("Invalid margin sample")
    levels = sorted({x for x, _ in samples})
    candidates = {0.0, math.nextafter(levels[0], -math.inf), levels[-1]}
    candidates.update((a + b) / 2 for a, b in itertools.pairwise(levels))
    return max(
        candidates, key=lambda c: (sum((x > c) == y for x, y in samples), -abs(c), -c)
    )


def cutoff_results():
    import struct

    tr.checked()
    compact.checked()
    answers = checked()
    train = [y for _, _, _, y in compact.rows()[:216]]
    test = [y for _, y in pos.inputs()]

    def load(path, stride, ys):
        margins = []
        winners = []
        with path.open("rb") as stream:
            for i, y in enumerate(ys):
                stream.seek((i + 1) * stride - 16)
                logits = struct.unpack("<4f", stream.read(16))
                winners.append(f.winner(logits))
                margins.append((logits[0] - logits[1], y == v.YES))
        return margins, winners

    result = []
    for w, path in zip(WIDTHS, (tr.TRACE, compact.RESIDUAL), strict=True):
        fit, _ = load(path, tr.STRIDE, train)
        src = marker(w).with_suffix(".control")
        if checksum(src) != read(marker(w))["hashes"][0]:
            raise ValueError("Different control scores")
        panel, base = load(src, f.CAPTURE.size, test)
        if base != answers[w]["answer"] or not set(base) <= {v.YES, v.NO}:
            raise ValueError("Not the same binary choices")

        def correct(rows, cut):
            return sum((x > cut) == y for x, y in rows)

        global_fit = threshold(fit)
        positive = threshold(fit[::3])
        negative = threshold([r for i, r in enumerate(fit) if i % 3])
        result.append(
            row(
                w,
                correct(panel, 0),
                f"{global_fit:.4f}",
                correct(panel, global_fit),
                correct(panel[::4], positive)
                + sum(correct(panel[j::4], negative) for j in (1, 2, 3)),
                correct(panel, threshold(panel)),
                sum(correct(panel[j::4], threshold(panel[j::4])) for j in range(4)),
                len(summary(answers[w]["selected"])["All"]),
            )
        )
    return [
        "### How much can a change in answer preference explain?",
        "",
        "This retrospective diagnostic uses first choices only. Predict YES if its original score minus the NO score exceeds a threshold. Fit on the same 216 original questions as the readout, with ties resolved toward zero. Two cutoffs fit “at least” separately and pool the lower-than phrasings. For the last two cutoff controls, use all 864 answers to choose the best single threshold or one per wording. Those columns are optimistic bounds for these rules on this sample. They have no role in training, generation or choosing the layer.",
        "",
        "| Width | Original /864 | Fitted cutoff | One fitted /864 | Two fitted /864 | Best possible one /864 | Best possible four /864 | Selected readout /864 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *result,
        "",
    ]


def report():
    if not TRAIN.is_file():
        return []
    chosen = checked_train()
    rows = []
    for width in WIDTHS:
        state = chosen[width]
        for site in dict.fromkeys((state["site"], 51)):
            rows.append(row(width, label(site), *state["ranking"][site]))
    lines = [
        "### Is a comparison readable before the model answers?",
        "",
        "Fit a separate linear readout to the last prompt position at each of 52 boundaries. The training examples are 216 prompts from twelve records. The deliberating teacher answered each correctly. Each prediction here withholds all eighteen prompts of one record. Select by complete six-answer sets, then complete nine-answer sets, then individual questions. The selected scores are optimistic because these records chose the site. Low uses 1.62 GB and Compact uses 1.38 GB.",
        "",
        "| Width | Boundary | Six /48 | Nine /24 | Right /216 |",
        "|---|---|---:|---:|---:|",
        *rows,
        "",
    ]
    if not DONE.is_file():
        return lines
    data = checked()
    rows = []
    for width in WIDTHS:
        prior = summary(data[width]["answer"])
        for arm in METHODS:
            scores = summary(data[width][arm])
            for name in ("Wave", "Quake", "Wind"):
                hits = scores[name]
                old = prior[name]
                rows.append(
                    row(
                        width,
                        arm,
                        name,
                        len(hits),
                        len(hits - old),
                        len(old - hits),
                        *(
                            len(scores[name + " " + op])
                            for op in ("Below", "Less than", "Strictly under", "Twelve")
                        ),
                    )
                )
    return (
        lines
        + [
            "The sites were frozen before the transfer activations were measured. Each width reproduced all 864 uninstrumented vectors and scores. Answer is the model’s first token. Selected and Final use the readout at the selected boundary and final residual respectively. Other width uses the other file’s chosen direction at its own layer and matches projection means and standard deviations on the calibration records. The comparison is exploratory because the answer totals for the wider student were already known.",
            "",
            "Each probe must choose YES or NO. Counts exclude citations and do not measure a complete answer. Each negative wording also requires the corresponding three “at least” decisions. Twelve requires every comparison for that record and subject. Gains and losses use the model’s own first token at that width.",
            "",
            "| Width | Decision | Subject | Right /288 | Gained | Lost | Below /24 | Less than /24 | Strictly under /24 | Twelve /24 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
        ]
        + cutoff_results()
    )


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select()
    elif sys.argv[1] == "score":
        evaluate()
    else:
        capture(sys.argv[1])
