"""Transfer saved folded factors without fitting the recipients' activation paths."""

import math
import sys
from pathlib import Path
from statistics import fmean

import dense_flow as flow
import dense_recover_trial as earlier
import dense_stream_projection as local
from binding_portable import checksum
from followups import row
from width_study import read

fold, p, c, r, plan = local.fold, local.p, local.c, local.r, local.plan
v = earlier.p
SMALL = (v.LOCAL, v.CONDITIONAL)
WIDE = (c.d.PACKED, c.d.ORIGINAL)
ORDER = (*SMALL, *WIDE)
START = "**Do the saved corrections travel to other checkpoints?**"


def marker(k):
    if k not in ORDER:
        raise ValueError("Unknown recipient")
    return fold.ROOT / ("transfer-" + k + ".json")


def manifest(k):
    marker(k)
    if k in SMALL:
        return earlier.marker(k, earlier.TRACE)
    return c.d.TRACED if k == c.d.ORIGINAL else flow.marker(k)


def config(k):
    return {
        "script": checksum(Path(__file__)),
        "method": local.config(),
        "reference": read(local.DONE)["digest"],
        "projection": checksum(Path(local.__file__)),
        "recipient": k,
        "history": checksum(manifest(k)),
        "mapping": read(v.DONE)["digest"] if k in SMALL else None,
    }


def recipient(k):
    import numpy as np

    marker(k)
    if k in SMALL:
        earlier.traced(k)
        spec = v.verify(k)
        model = v.paths(k)[0]
        raw = manifest(k).with_suffix(".bin")
        if read(manifest(k))["config"]["model"] != spec["model"]:
            raise ValueError("Different channel selection")
    else:
        if k == c.d.ORIGINAL:
            c.d.traced()
            raw = c.d.TRACE
        else:
            flow.checked(k)
            raw = flow.binary(k)
        model = c.d.model(k)
        if checksum(model) != flow.t.info(k)["model"]:
            raise ValueError("Changed recipient")
    n = 256 if k in SMALL else 768
    if raw.stat().st_size != n * c.trace.STRIDE:
        raise ValueError("Incomplete history")
    cache = np.memmap(raw, dtype="<f4", mode="r", shape=(n, c.trace.STRIDE // 4))[-256:]
    return model, cache


def indices(drop):
    import numpy as np

    if (
        len(drop) != v.f.DROP
        or sorted(set(drop)) != drop
        or min(drop) < 0
        or max(drop) >= v.f.GROUPS
    ):
        raise ValueError("Changed channel order")
    blocks = [j for j in range(v.f.GROUPS) if j not in drop]
    return (np.asarray(blocks)[:, None] * v.f.BLOCK + np.arange(v.f.BLOCK)).ravel()


def selection(k, key, recipient_tensor, donor_tensor, cuts):
    import numpy as np

    if k not in SMALL:
        if tuple(recipient_tensor.shape) != tuple(donor_tensor.shape):
            raise ValueError("Wrong full-width tensor")
        return slice(None)
    if recipient_tensor.tensor_type != donor_tensor.tensor_type:
        raise ValueError("Changed channel coding")
    if ".ffn_" not in key:
        if not np.array_equal(donor_tensor.data, recipient_tensor.data):
            raise ValueError("Changed attention weights")
        return slice(None)
    layer = int(key.split(".")[1])
    ids = indices(cuts[layer]["scores"][k]["drop"])
    if not np.array_equal(donor_tensor.data[..., ids, :], recipient_tensor.data):
        raise ValueError("Incorrect feed-forward row map")
    return ids


def features(raw, g, eps, j):
    import numpy as np

    base = plan.reads(raw, g, eps)
    x = p.keep(plan.reads(raw, g, eps, j), 1, j)
    keep = p.keep(base, 1, j)
    scale = np.einsum("ij,ij->i", x, keep) / np.einsum("ij,ij->i", keep, keep)
    if not np.allclose(x, keep * scale[:, None], rtol=1.0e-10, atol=1.0e-10):
        raise ValueError("Changed reduced denominator")
    return x, base[:, j * p.CUT : (j + 1) * p.CUT], scale


def measure(gg, t, rows, whole, inputs, tables, j):
    x, y, scale = inputs
    b = fold.columns(gg, t, j).astype(float)
    delta = local.target(whole, y @ b.T, scale)
    scores = {}
    left, right = t.name + ".lora_a", t.name + ".lora_b"
    for arm in fold.EDITS:
        src = tables[arm]
        moved = {left: src[left], right: src[right][rows]}
        correction = local.update(x, moved, t.name)
        scores[arm] = r.recovered(delta, correction)
    return scores


def summarize(data, reference):
    if set(data) != set(fold.LAYOUTS):
        raise ValueError("Missing width")
    scores, wins, record = {}, {}, []
    for k, table in data.items():
        if set(table) != set(local.NAMES) or any(
            set(d) != set(fold.EDITS)
            or d[fold.ZERO] != [0.0] * 8
            or any(
                len(v) != 8 or not all(math.isfinite(z) and z <= 1 for z in v)
                for v in d.values()
            )
            for d in table.values()
        ):
            raise ValueError("Bad recipient results")
        stats = {
            m: [fmean(a[m][i] for a in table.values()) for i in range(8)]
            for m in fold.EDITS
        }
        controls = (r.STATE, r.SHAM, fold.ZERO)
        valid = [
            stats[r.TRUE][j] > max(stats[m][j] for m in controls) for j in range(4, 8)
        ]
        retained = [
            stats[r.TRUE][j] >= 0.5 * reference[k][r.TRUE][j] for j in range(4, 8)
        ]
        wins[k] = [
            sum(a[r.TRUE][j] > max(a[m][j] for m in controls) for a in table.values())
            for j in range(4, 8)
        ]
        scores[k] = stats
        record.append([sum(valid), sum(retained)])
    return scores, wins, record


def reference():
    return local.summary(local.checked()["measurements"])[0]


def checked(k, path=None):
    data = c.load(path or marker(k), config(k))
    results = summarize(data["rows"], reference())
    if data["decision"] != results[2]:
        raise ValueError("Transfer decisions changed")
    return results


def run(k):
    import bit_tensors

    if marker(k).is_file():
        return checked(k)
    cfg = config(k)
    ref = reference()
    model, cache = recipient(k)
    gg = bit_tensors.library()
    c.verify_source()
    _, adapters = local.inventory(gg)
    donor = {t.name: t for t in gg.GGUFReader(str(c.BASE)).tensors}
    q = gg.GGUFReader(str(model))
    src = {t.name: t for t in q.tensors}
    cuts = v.files()["layers"] if k in SMALL else None
    eps = float(q.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    out = {key: {} for key in fold.LAYOUTS}
    for i, g in enumerate(plan.gains(q)[:-1]):
        raw = cache[:, i * p.FULL : (i + 1) * p.FULL]
        full = plan.reads(raw, g, eps)
        inputs = {key: features(raw, g, eps, p.EXPECTED[key]) for key in fold.LAYOUTS}
        for name in fold.keys(i):
            t = src[name]
            keep = selection(k, name, t, donor[name], cuts)
            w = gg.dequantize(t.data.reshape(int(t.shape[1]), -1), t.tensor_type)
            whole = full @ w.astype(float).T
            del w
            for key in fold.LAYOUTS:
                out[key][name] = measure(
                    gg, t, keep, whole, inputs[key], adapters[key], p.EXPECTED[key]
                )
        if i % 10 == 0:
            print("Recipient", k, "verified through site", i + 1, flush=True)
    result = summarize(out, ref)[2]
    c.save(
        marker(k), cfg, {"rows": out, "decision": result}, lambda file: checked(k, file)
    )
    print("Verified frozen transfer", k, result, flush=True)


def report():
    rows, records = [], []
    for k in ORDER:
        if not marker(k).is_file():
            continue
        scores, wins, flags = checked(k)
        for key, (positive, retained) in zip(fold.LAYOUTS, flags, strict=True):
            block = p.EXPECTED[key]
            for mode in (r.STATE, r.SHAM, r.TRUE):
                rows.append(
                    row(k, block, mode, *(f"{100 * x:.3f}" for x in scores[key][mode]))
                )
            records.append(row(k, block, positive, retained, *wins[key]))
    if not rows:
        return []
    return [
        START
        + " [Keep all learned factors frozen](ACTIVATIONS.md#can-we-move-the-same-correction-to-different-weight-files). Apply the corresponding output rows to each recipient's weights and stored inputs. Scores are percent of squared projection error removed in the same 256 check histories. Each entry averages 127 projections. All four recipients share ancestry with the original. No new model is generated by this computation.",
        "",
        "| File | Group | Fit | Prompt | Half | End | Tool | Prompt change | Half change | End change | Tool change |",
        "|---|---:|---|" + "---:|" * 8,
        *rows,
        "",
        "Lead counts change means above all three controls out of four. Retain counts means reaching half the original paired score out of four. The last four columns count projections where the paired fit beats all controls out of 127. Require four on both groups to pass each check.",
        "",
        "| File | Group | Lead | Retain | Prompt | Half | End | Tool |",
        "|---|" + "---:|" * 7,
        *records,
        "",
    ]


def jobs():
    from campaign import Work

    for k in ORDER:
        yield Work(
            "stream-transfer-columns-" + k,
            marker(k),
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--stream-transfer",
                k,
            ),
            (
                local.DONE,
                manifest(k),
                v.DONE,
                c.SEEN,
                *(fold.marker(a) for a in fold.LAYOUTS),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
