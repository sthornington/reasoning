"""Make a two-channel comparison quiet on prefixes that still need evidence."""

import math

import rule_vote_product_write as w
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = w.p.ROOT.parent / "rank/independent/positions/decode/product/wait/edits"
DONE = ROOT / "export.json"
SEED = 317021
MODES = ("number", "both", "random")


class Conditional:
    def __init__(self, original):
        self.original = original
        self.width, self.base, self.PARENT = (
            original.width,
            original.base,
            original.PARENT,
        )
        self.ROOT = ROOT / self.width
        self.DONE = DONE
        self.plain = original.prefix + "-25-on"
        self.prefix = "wait" + original.prefix[-3:]
        self.ARMS = tuple(self.prefix + "-" + m for m in MODES)
        self.reset = self.prefix + "-origin"
        self.CONTROLS = {
            k: (self.PARENT, self.plain, *(c for c in self.ARMS if c != k))
            for k in self.ARMS
        }

    def model(self, k):
        if k not in self.ARMS:
            raise ValueError("Unregistered model")
        return self.ROOT / (k + ".base.gguf")

    def path(self, k):
        self.model(k)
        return self.original.path(self.plain)

    def records(self):
        return records()


SMALL, WIDE = map(Conditional, w.STUDIES)
STUDIES = (SMALL, WIDE)


def config():
    import rule_vote_wait as wait

    d = wait.d
    return {
        "version": 1,
        "seed": SEED,
        "original": read(w.DONE)["digest"],
        "modes": list(MODES),
        "training": d.train_cfg(),
        "inputs": wait.PIN,
        "captures": {s.width: read(wait.marker(s.width))["hashes"] for s in STUDIES},
    }


def constrain(x, missing, base):
    import numpy as np

    if (
        x.shape[1] != missing.shape[1]
        or base.shape != (x.shape[1], 2)
        or len(x) + len(missing) > x.shape[1] - 2
    ):
        raise ValueError("Wrong dimensions")
    states = np.concatenate([x, missing])
    if not np.isfinite(states).all() or not np.isfinite(base).all():
        raise ValueError("Nonfinite features")
    q, r = np.linalg.qr(states.T, mode="reduced")
    if np.min(np.abs(np.diag(r))) < 1e-8:
        raise ValueError("Dependent evidence states")
    target = np.zeros((len(states), 2))
    target[len(x) :] = -missing @ base
    change = q @ np.linalg.solve(r.T, target)
    rng = np.random.default_rng(SEED)
    noise = rng.normal(size=base.shape)
    span = q[:, : len(x)]
    noise -= span @ (span.T @ noise)
    control = (
        np.linalg.qr(noise, mode="reduced")[0] @ np.linalg.qr(change, mode="reduced")[1]
    )
    if (
        not np.allclose(states @ change, target, atol=1e-8)
        or not np.allclose(x @ control, 0, atol=1e-8)
        or not np.allclose(
            change.T @ change, control.T @ control, rtol=1e-9, atol=1e-13
        )
    ):
        raise ValueError("Failed constraints")
    return {
        "number": base + change * [0, 1],
        "both": base + change,
        "random": base + control,
    }


def packed(rows):
    op, num = rows.T
    return {"gate": w.quantize([op, -op]), "up": w.quantize([num, num])}


def extract(gg, tables, pair, states, expected):
    import numpy as np

    raw = []
    for name in ("gate", "up"):
        table = tables["blk.25.ffn_" + name + ".weight"]
        x = table.data.reshape(-1, 1728)[pair]
        if not np.array_equal(x, expected[name]):
            raise ValueError("Reloaded row changed")
        raw.append(gg.dequantize(x, table.tensor_type).astype("d"))
    gate, up = raw
    if not np.array_equal(up[0], up[1]):
        raise ValueError("Unequal numerical rows")
    g = states @ gate.T
    u = states @ up.T
    out = g / (1 + np.exp(-g)) * u
    sign = out[:, 0] - out[:, 1]
    if not np.isfinite(sign).all():
        raise ValueError("Nonfinite response")
    return sign


def summary(y, output):
    import numpy as np

    import rule_vote_wait as wait

    n = len(y)
    if len(output) != n + wait.N * 2:
        raise ValueError("Incomplete calibration")
    return [
        int(((output[:n] > 0) == (y > 0)).sum()),
        *[
            float(np.mean(np.abs(a)))
            for a in (output[:n], output[n : n + wait.N], output[n + wait.N :])
        ],
    ]


def fit(s, gg, original):
    import rule_vote_wait as wait

    d = wait.d
    f = wait.f
    import numpy as np

    src = s.original.model(s.plain)
    parent = original["files"][s.plain]
    if checksum(src) != parent["model"]:
        raise ValueError("Changed source")
    info = original["sites"][s.plain]
    pair = info["pair"]
    tables = {t.name: t for t in gg.GGUFReader(str(src)).tensors}
    scales = tables["blk.25.ffn_norm.weight"].data.ravel().astype("d")
    x = f.normalize(d.training(s.width)[:, 50])
    y = d.labels()
    raw = np.memmap(
        wait.marker(s.width).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(wait.N * 2, d.tr.STRIDE // 4),
    )
    missing = f.normalize(raw[:, 50 * 3072 : 51 * 3072]) * scales
    base = (x.T @ f.ridge(x @ x.T, f.labels(y, 3)[:, 1:])) / scales[:, None]
    base[:, 1] *= info["scale"]
    x = x * scales
    modes = constrain(x, missing[: wait.N], base)
    all_states = np.vstack([x, missing])
    vals = {s.plain: summary(y, extract(gg, tables, pair, all_states, packed(base)))}
    files = {}
    s.ROOT.mkdir(parents=True, exist_ok=True)
    for key, mode in zip(s.ARMS, MODES, strict=True):
        edits = {}
        rows = packed(modes[mode])
        for name, values in rows.items():
            table = tables["blk.25.ffn_" + name + ".weight"]
            if int(table.tensor_type) != 12:
                raise ValueError("Unexpected packing")
            for idx, value in zip(pair, values, strict=True):
                edits[int(table.data_offset) + idx * len(value)] = value.tobytes()
        sha = w.copy_changed(src, s.model(key), edits)
        if checksum(s.model(key)) != sha:
            raise ValueError("File changed after copy")
        fresh = {t.name: t for t in gg.GGUFReader(str(s.model(key))).tensors}
        vals[key] = summary(y, extract(gg, fresh, pair, all_states, rows))
        files[key] = {**parent, "model": sha}
        print("Reloaded", key, vals[key], flush=True)
    if checksum(src) != parent["model"]:
        raise ValueError("Edited parent")
    return files, vals


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data["files"]) != {k for s in STUDIES for k in s.ARMS}
        or set(data["metrics"]) != {k for s in STUDIES for k in (s.plain, *s.ARMS)}
    ):
        raise ValueError("Different deployment")
    original = w.records()
    for s in STUDIES:
        prior = original["files"][s.plain]
        hashes = {prior["model"]}
        for key in s.ARMS:
            rec = data["files"][key]
            if (
                rec["model"] in hashes
                or {**rec, "model": prior["model"]} != prior
                or s.model(key).stat().st_size + s.path(key).stat().st_size
                != prior["bytes"]
                or checksum(s.path(key)) != prior["sha256"]
            ):
                raise ValueError("Wrong model, size or adapter")
            hashes.add(rec["model"])
        for key in (s.plain, *s.ARMS):
            correct, *means = data["metrics"][key]
            if not (
                type(correct) == int
                and 0 <= correct <= 216
                and len(means) == 3
                and all(math.isfinite(v) and v >= 0 for v in means)
            ):
                raise ValueError("Invalid channel measurement")
    return data


def run():
    import rule_vote_wait as wait

    d = wait.d
    import bit_tensors

    gg = bit_tensors.library()
    original = w.records()
    d.tr.checked()
    d.compact.checked()
    cfg = config()
    data = {"files": {}, "metrics": {}}
    for s in STUDIES:
        wait.checked(s.width)
        files, metrics = fit(s, gg, original)
        data["files"].update(files)
        data["metrics"].update(metrics)
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)


def prepare_job():
    import rule_vote_wait as wait
    from campaign import Work

    return Work(
        "vote-wait-export",
        DONE,
        ("./torch-run", "rule_vote_conditional.py"),
        (w.DONE, *(wait.marker(s.width) for s in STUDIES)),
    )


def early_jobs():
    import rule_anchor_trial as a
    import rule_vote_product_trial as t

    yield prepare_job()
    for idx in (1, 0, 2):
        for s in STUDIES:
            yield a.job(s.ARMS[idx], "direct")
        for s in STUDIES:
            yield t.job(s, s.ARMS[idx], "independent")
    for s in STUDIES:
        yield a.job(s.reset, "direct")
        yield t.job(s, s.reset, "independent")


def extra_jobs():
    import rule_anchor_trial as a
    import rule_vote_product_trial as t

    for s in STUDIES:
        for k in (*s.ARMS, s.reset):
            yield t.job(s, k, "third")
            if s != WIDE:
                yield a.job(k, "year")
    for panel in ("fresh", "locked"):
        for s in STUDIES:
            for k in s.ARMS:
                if k != WIDE.ARMS[1]:
                    yield a.job(k, panel)


if __name__ == "__main__":
    run()
