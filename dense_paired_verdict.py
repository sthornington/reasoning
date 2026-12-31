"""Learn one-input verdicts from the paired preference of a wider deployment."""

import math
import sys
from pathlib import Path

import dense_budget_force as branch
import dense_verdict_basis as v
from binding_portable import checksum
from width_study import read

f, d, b, c = v.f, v.d, v.b, v.c
ROOT = d.ROOT / "paired"
WIDE = branch.trial.pack.WIDE
PAIR, SINGLE, MISMATCH, RAW = RULES = ("pair", "affirm", "reflect", "unassisted")
RESTORE = "restore"


def marker(k):
    if k not in d.FILES:
        raise ValueError("Wrong student")
    return ROOT / k / "edits.json"


def path(k, rule):
    if rule not in RULES:
        raise ValueError("Wrong edit")
    return marker(k).parent / (rule + ".gguf")


def config(k):
    return {
        "driver": checksum(Path(__file__)),
        "basis": read(v.marker(k))["digest"],
        "training": v.cfg(k),
        "sorter": checksum(Path(v.__file__)),
        "reader": checksum(Path(branch.__file__)),
        "wide": read(branch.marker(WIDE))["digest"],
        "rules": list(RULES),
    }


def targets(items, gaps, gold):
    import numpy as np

    keys = [(q["identity"], q["step"], q["side"], q["above"]) for q in items]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Missing or duplicated comparison")
    scores = dict(zip(keys, gaps, strict=True))
    vote = dict(zip(keys, gold, strict=True))
    raw = {rule: [] for rule in RULES}
    for key in keys:
        i, step, side, above = key
        partner = (i, step, side, not above)
        reflected = (i, -step, side, not above)
        if (
            partner not in scores
            or reflected not in scores
            or vote[key] not in (-1, 1)
            or vote[partner] != -vote[key]
            or not math.isfinite(scores[key])
        ):
            raise ValueError("Invalid or incomplete contrast")
        diff = (scores[key] - scores[partner]) / 2
        raw[PAIR].append(diff)
        raw[RAW].append(diff)
        raw[SINGLE].append(scores[key] if above else -scores[partner])
        raw[MISMATCH].append((scores[key] - scores[reflected]) / 2)
    y = np.asarray(gold, dtype=float)
    targets, disagreements = {}, {}
    for name, values in raw.items():
        z = np.array(values, dtype=float)
        disagreements[name] = int(np.sum(z * y <= 0))
        z = np.clip(z, -5, 5) if name == RAW else y * np.clip(z * y, 1, 5)
        norm = np.sqrt(np.mean(z * z))
        if not 0 < norm < math.inf:
            raise ValueError("Empty target")
        targets[name] = z * (3 / norm)
    return targets, disagreements


def checked(k, file=None):
    record = c.load(file or marker(k), config(k))
    original = read(d.marker(k))["config"]
    if (
        set(record["files"]) != set(RULES)
        or record["control"] != read(v.marker(k))["data"]["files"][v.LONG]["adapter"]
    ):
        raise ValueError("Missing rules or different control")
    for rule, rec in record["files"].items():
        if (
            any(rec[j] != original[j] for j in ("parameters", "bytes", "model"))
            or rec["adapter"] != checksum(path(k, rule))
            or rec["size"] != path(k, rule).stat().st_size
            or not 0 <= rec["disagree"] <= d.TRAIN
            or len(rec["estimate"]) != 4
            or not all(math.isfinite(x) and x >= 0 for x in rec["estimate"])
        ):
            raise ValueError("Invalid export")
    return record


def build(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    dst = marker(k)
    if dst.is_file():
        return checked(k)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cfg = config(k)
    prior = v.checked(k)
    source, (model, adapter) = d.base(k)
    capture = d.checked(k)
    samples = list(b.cases.cases())[: d.TRAIN]
    labels = f.targets(samples, b.checked(b.TEACHER)[1]["trials"])
    branch.checked(WIDE)
    records = c.load(branch.marker(WIDE), branch.config(WIDE))
    gaps = [
        meta[1] for meta, _ in records[branch.NATURAL][branch.e.ORDERS[0]][: d.TRAIN]
    ]
    signals, disagreements = targets(samples, gaps, labels[f.LONG])

    gg = bit_tensors.library()
    weights = {t.name: t for t in gg.GGUFReader(str(model)).tensors}
    if "output.weight" in weights:
        raise ValueError("Untied embeddings")
    token = weights["token_embd.weight"]
    rows = gg.dequantize(
        token.data.reshape(131072, -1)[[b.n.YES, b.n.NO]], token.tensor_type
    ).astype(float)
    head = (rows[0] - rows[1]) * weights["output_norm.weight"].data.ravel()
    mats = {t.name: t.data for t in gg.GGUFReader(str(adapter)).tensors}
    first, second = (mats[q].astype(float) for q in (f.A, f.B))
    width = d.width(k)
    arr = (
        np.fromfile(d.trace(k), dtype="<f4")
        .reshape(d.COUNT, width + d.DIM)
        .astype(float)
    )
    x, y = arr[:, :width], arr[:, width:]
    scale = np.sqrt(np.mean(y**2, axis=1) + 1e-5)
    normalized = x / scale[:, None]
    margin = np.array([s[0] - s[1] for _, _, s in capture["scores"]])
    basis = v.split(first, second, head, normalized)
    original = 2 * (normalized @ first.T) @ second.T
    control = f.regress(x, scale, margin, labels)
    a, z, _, _ = v.aligned(first, second, head, basis, control, v.LONG)
    saved = {t.name: t.data for t in gg.GGUFReader(str(v.path(k, v.LONG))).tensors}
    if not np.array_equal(a, saved[f.A]) or not np.array_equal(z, saved[f.B]):
        raise ValueError("Cannot reproduce teacher control")
    files = {}
    for name, target in signals.items():
        # The original solver multiplies inputs by three. Use the same three-column solve.
        w = f.regress(x, scale, margin, dict.fromkeys(f.FIXED, target / 3))
        a, z, _, _ = v.aligned(first, second, head, basis, w, v.LONG)
        out = path(k, name)
        save_adapter(gg, out, {**mats, f.A: a, f.B: z}, len(mats))
        if (
            a.shape != first.shape
            or z.shape != second.shape
            or out.stat().st_size != adapter.stat().st_size
        ):
            raise ValueError("Changed deployment")
        estimate = f.summary(a, z, normalized, original, head, margin, labels[f.LONG])
        files[name] = {
            "model": source["model"],
            "adapter": checksum(out),
            "bytes": model.stat().st_size + out.stat().st_size,
            "parameters": source["parameters"],
            "size": out.stat().st_size,
            "estimate": estimate,
            "disagree": disagreements[name],
        }
        print(k, name, disagreements[name], estimate, flush=True)
    if [checksum(x) for x in (model, adapter)] != [source["model"], source["adapter"]]:
        raise ValueError("Modified parent")
    record = {"files": files, "control": prior["files"][v.LONG]["adapter"]}
    c.save(dst, cfg, record, lambda file: checked(k, file))


def jobs():
    from campaign import Work

    for k in d.FILES:
        yield Work(
            "paired-fit-" + k,
            marker(k),
            ("./run-block-cut", "--paired-verdict", k),
            (v.marker(k), branch.marker(WIDE), b.marker(b.TEACHER)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build(sys.argv[1])
