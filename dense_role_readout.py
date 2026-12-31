"""Intervene on the learned question contrast in a reconstructed two-token margin."""

import sys
from pathlib import Path

import dense_role_capture as capture
from binding_portable import checksum
from followups import row
from width_study import read

fit, probe = capture.fit, capture.probe
BASE, SEMANTIC, WORD, NEGATE, ZERO, VALUE = ARMS = (
    "original",
    "meaning",
    "word",
    "negate",
    "zero",
    "value",
)
START = "**What does the learned question signal encode after an operand swap?**"


def marker(k):
    return capture.study().stage(k).marker(k).parent / "margin.json"


def config(k):
    return {
        "study": checksum(Path(__file__)),
        "fit": read(fit.marker(k))["digest"],
        "states": read(capture.study().stage(k).marker(k))["digest"],
        "generated": read(probe.stage().marker(k + "-" + fit.PRODUCT))["digest"],
    }


def patch(gate, up, arm):
    import numpy as np

    if (
        arm not in ARMS
        or gate.shape != up.shape
        or gate.ndim != 2
        or gate.shape[1] != fit.N
        or len(gate) % 4
    ):
        raise ValueError("Expected complete quartets")
    g, v = gate.copy(), up.copy()
    swapped = np.arange(len(gate)).reshape(-1, 4)[:, 2:].ravel()
    if arm == VALUE:
        v[swapped, :2] = up[swapped ^ 3, :2]
    elif arm != BASE:
        mean = (gate[:, 0] + gate[:, 1]) / 2
        half = (gate[:, 0] - gate[:, 1]) / 2
        if arm == SEMANTIC:
            desired = half[swapped ^ 3]
        elif arm == WORD:
            desired = half[swapped ^ 2]
        elif arm == NEGATE:
            desired = -half[swapped]
        else:
            desired = 0.0
        g[swapped, 0] = mean[swapped] + desired
        g[swapped, 1] = mean[swapped] - desired
    return g, v


def checked(k, path=None):
    doc = fit.c.load(path or marker(k), config(k))
    if set(doc) != {*ARMS, "question", "measurement"}:
        raise ValueError("Missing interventions")
    for name, signs in doc.items():
        if len(signs) != probe.N or any(
            type(v) != int or v not in (0, 1, -1) for v in signs
        ):
            raise ValueError("Invalid margin sign")
        if name in ARMS and any(
            v != doc[BASE][i] for i, v in enumerate(signs) if not i & 2
        ):
            raise ValueError("Changed normal answer")
    return doc


def run(k):
    import numpy as np

    import bit_tensors

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    original = capture.checked(k)
    gg = bit_tensors.library()
    doc = fit.checked(k)
    idx = doc["indices"]
    stage = capture.study().stage(k)
    info, (model, adapter) = stage.prior.pack.verify(k)
    width = info["widths"][-1]

    def load(file):
        return {v.name: v for v in gg.GGUFReader(str(file)).tensors}

    before, after = load(model), load(fit.model(k))
    old, new = (
        {n: v.data for n, v in load(path).items()}
        for path in (adapter, fit.path(k, fit.PRODUCT))
    )
    a, b = fit.prior.A, fit.prior.B
    mask = np.ones(width, dtype=bool)
    mask[idx] = False
    if (
        old.keys() != new.keys()
        or any(
            not np.array_equal(old[key], new[key]) for key in old if key not in (a, b)
        )
        or not np.array_equal(old[a][:, mask], new[a][:, mask])
        or any(
            not np.array_equal(old[b][:, sl], new[b][:, sl])
            for sl in (slice(None, fit.SLOTS.start), slice(fit.SLOTS.stop, None))
        )
    ):
        raise ValueError("Unexpected adapter change")
    data = np.fromfile(
        stage.trace(k), dtype="<f4", count=probe.N * (width + fit.DIM)
    ).reshape(probe.N, -1)
    z, r = data[:, :width].copy(), data[:, width:].copy()
    prefix = "blk.25.ffn_"
    down = fit.unpack(gg, before[prefix + "down.weight"])
    state = fit.reconstruct(gg, k, z, r, down, old, len(z))
    pre = state * after[prefix + "norm.weight"].data.ravel()
    gate, up = (
        pre @ fit.unpack(gg, after[prefix + name + ".weight"])[idx].T
        for name in ("gate", "up")
    )
    token = before["token_embd.weight"]
    head = gg.dequantize(
        token.data.reshape(131072, -1)[original["tokens"][:2]], token.tensor_type
    ).astype(float)
    readout = (head[0] - head[1]) * before["output_norm.weight"].data.ravel()

    def projection(mats):
        return (mats[b].astype(float) @ mats[a][:, idx].astype(float)) * (
            8 / len(mats[a])
        )

    prior = down[:, idx] + projection(old)
    current = fit.unpack(gg, after[prefix + "down.weight"])[:, idx] + projection(new)
    weight = readout @ current
    if (
        np.any(weight[3:])
        or not weight[0] > 0 > weight[1]
        or not np.array_equal(up[:, 0], up[:, 1])
    ):
        raise ValueError("No isolated comparison")
    scale = fit.rms(r).ravel()
    start = np.array(fit.old.base.margins(original["records"][: probe.N]))
    without = start - (z[:, idx] @ (readout @ prior)) / scale

    def signs(v):
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite margin")
        return np.sign(v).astype(int).tolist()

    def margin(g, u):
        return signs(without + ((fit.silu(g) * u) @ weight) / scale)

    result = {arm: margin(*patch(gate, up, arm)) for arm in ARMS}
    if margin(gate, up) != result[BASE]:
        raise ValueError("Changed receiver")
    result["question"] = signs(gate[:, 0] - gate[:, 1])
    result["measurement"] = signs(up[:, 0])
    fit.c.save(marker(k), cfg, result, lambda p: checked(k, p))
    print("Verified margin interventions", k, flush=True)


def matches(xs, ys):
    return {i for i, (x, y) in enumerate(zip(xs, ys, strict=True)) if x == y and y != 0}


def analysis(doc, rows):
    qs = list(probe.cases())

    def sign(x):
        return 1 if x else -1

    emitted = [
        {"YES": 1, "NO": -1, None: 0}[probe.source.training.source.score(q, r, 24)[0]]
        for q, r in zip(qs, rows, strict=True)
    ]
    valid = sum(v != 0 for v in emitted)
    agree = len(matches(doc[BASE], emitted))
    truth = [sign(q["gold"] == "YES") for q in qs]
    direction = [sign(q["above"] != q["reverse"]) for q in qs]
    measurement = [sign(q["step"] > 0) for q in qs]
    if any(x * y != z for x, y, z in zip(direction, measurement, truth, strict=True)):
        raise ValueError("Invalid semantic factors")
    swapped = {i for i, q in enumerate(qs) if q["reverse"]}
    ordinary = set(range(probe.N)) - swapped
    correct = matches(doc[BASE], truth)
    ceiling = len(probe.complete(correct | swapped, 4))
    summary = [
        valid,
        agree,
        "yes" if valid and 100 * agree >= 98 * valid else "no",
        ceiling,
    ]
    for x, y in ((doc["question"], direction), (doc["measurement"], measurement)):
        good = matches(x, y)
        summary.extend([len(good & ordinary), len(good & swapped)])
    by_arm = {}
    for arm in ARMS:
        after = matches(doc[arm], truth)
        change = [
            len(after & set(range(i, i + 32))) - len(correct & set(range(i, i + 32)))
            for i in range(0, probe.N, 32)
        ]
        by_arm[arm] = [
            len(after & swapped),
            len(after - correct),
            len(correct - after),
            len(probe.complete(after, 4)),
            sum(i in after and i ^ 2 in after for i in ordinary),
            sum(v > 0 for v in change),
            sum(v < 0 for v in change),
        ]
    return summary, by_arm


def report():
    checks, changes = [], []
    for k in fit.FILES:
        if not marker(k).is_file():
            continue
        raw = probe.stage().experiment().checked(k + "-" + fit.PRODUCT)[1]
        summary, stats = analysis(checked(k), raw["trials"][probe.t.FIRST]["rows"])
        checks.append(row(k, *summary))
        changes.extend(row(k, name, *stats[name]) for name in ARMS)
    if not checks:
        return []
    return [
        START
        + " [Reconstruct the two output scores from the reloaded channels](ACTIVATIONS.md#can-the-internal-question-signal-explain-failures-on-reversed-operands). Agreement counts matches with valid generated verdicts. Require 98 percent to interpret this approximation. Ceiling counts quartets possible with all ordinary margin signs held fixed. Q counts correct directions accounting for order and M counts correct measurement signs. Each order has 192 prompts.",
        "",
        "| File | Valid | Agree | Pass | Ceiling /96 | Q ordinary | Q reversed | M ordinary | M reversed |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
        *checks,
        "",
        "Replace only the contrast of the first two gate inputs on reversed questions. Meaning borrows from an equivalent ordinary question. Word keeps the relation word and reverses the meaning. Negate flips the original contrast and Zero removes it. Value changes the two value inputs alone using the equivalent ordinary question. Gained and Lost compare with the unchanged margin. Pairs require both operand orders right. The last two columns count stations helped and hurt. No free generation or citation is credited here.",
        "",
        "| File | Intervention | Reversed /192 | Gained | Lost | Quartets /96 | Pairs /192 | Better /12 | Worse /12 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
    ]


def jobs():
    from campaign import Work

    for k, record in zip(fit.FILES, capture.jobs(), strict=True):
        yield record
        yield Work(
            "role-margin-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--role-margin", k),
            (record.marker,),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
