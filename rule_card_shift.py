"""Separate the original margin and the final-block adapter contribution."""

import math
from statistics import mean

import rule_card_live_report as live_report
import rule_card_path as path
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

live = live_report.live
grid = live.interaction
w = live.w
trace = w.trace
DONE = grid.ROOT / "components.json"
ARMS = ("late-write4", "late-write8", "late-permuted4", *grid.ARMS)


def job():
    from campaign import Work

    return Work(
        "rule-card-shift",
        DONE,
        ("./torch-run", "rule_card_shift.py"),
        (grid.DONE, w.LATE_DONE, path.marker("write4")),
    )


def config():
    files = {**grid.checked(), **w.checked(late=True)}
    return {
        "version": 1,
        "edits": {k: files[k]["sha256"] for k in ARMS},
        "trace": digest(read(trace.marker(w.BASE))),
        "reference": digest(read(path.marker("write4"))),
        "model": w.config(True)["model"],
    }


def checked():
    doc = read(DONE)
    data = doc["data"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data) != {"original", *ARMS}
        or any(len(v) != 576 or not all(map(math.isfinite, v)) for v in data.values())
    ):
        raise ValueError("Invalid margin forecasts")
    ref = read(path.marker("write4"))["rows"]
    errors = [abs(a - r[4]) for a, r in zip(data["original"], ref, strict=True)]
    if max(errors) > 0.05:
        raise ValueError("Base reconstruction failed")
    return data, errors


def addition(feats, hidden_scores, head, a, b):
    import numpy as np

    if (
        a.shape != (1, feats.shape[1])
        or b.shape != (head.shape[1], 1)
        or hidden_scores.shape != (len(feats), 4)
    ):
        raise ValueError("Unexpected rank or width")

    def margin(x):
        return x[:, 0] - np.max(x[:, 1:], axis=1)

    edited = hidden_scores + (feats @ a.T) @ (head @ b).T
    return margin(edited) - margin(hidden_scores)


def run():
    import numpy as np

    cfg = config()
    trace.checked(w.BASE)
    path.checked("write4")
    model = trace.t.study(w.BASE).path(w.BASE)
    g, head = w.read_head(model, w.config(True))
    raw = np.memmap(trace.root(w.BASE) / "features.bin", mode="r", dtype="<f4").reshape(
        576, 22, trace.STRIDE
    )
    features, margin, rms = grid.features(raw, head)
    scores = raw[:, -1, 8448:].astype("d") @ head.T / rms[:, None]
    data = {"original": margin.tolist()}
    for k in ARMS:
        f = g.GGUFReader(str(live.provider(k).path(k)))
        pieces = {t.name: t.data.astype("d") for t in f.tensors}
        names = ["blk.21.ffn_down.weight.lora_" + s for s in ("a", "b")]
        if set(names) != set(pieces):
            raise ValueError("Wrong projection")
        data[k] = addition(features, scores, head, *(pieces[n] for n in names)).tolist()
    if cfg != config() or checksum(model) != cfg["model"]:
        raise ValueError("Deployment changed")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    _, errors = checked()
    print(
        "Verified",
        len(data),
        "components",
        len(errors),
        "prompts",
        round(mean(errors), 5),
    )


def subsets(needed):
    return [j for j in range(96) if (j % 4 < 2) == needed]


def forecast(data, k, needed):
    ids = subsets(needed)
    base = data["original"]
    delta = data[k]
    ia, ib = 384, 480
    means = [
        mean(v[start + j] for j in ids) for v in (base, delta) for start in (ia, ib)
    ]
    totals = [
        sum(base[u + j] + delta[v + j] > 0 for j in ids)
        for u, v in ((ia, ia), (ib, ia), (ia, ib), (ib, ib))
    ]
    return means, totals


def parsed(k):
    _, data = live.checked(k, "year")
    book = live.season.b.load()
    out = []
    for side, qs in live_report.panels("year").items():
        db = {}
        for q, r in zip(qs, data[side]["rows"], strict=True):
            if q["uid"] != r["uid"]:
                raise ValueError("Misaligned display")
            db[q["name"], q["above"], q["condition"]] = r["actions"][0][0] == "facts"
        out.extend(
            db[name, above, condition]
            for name in book.TOPICS
            for above in (True, False)
            for condition in ("measurement", "wrong", "mismatch", "reading")
        )
    if len(out) != 192:
        raise ValueError("Missing paired records")
    return out


def report():
    if not DONE.exists():
        return []
    data, errors = checked()
    lines = []
    for k in ARMS:
        actual = parsed(k) if live.marker(k, "year").exists() else None
        for needed in (True, False):
            means, counts = forecast(data, k, needed)
            ids = subsets(needed)
            cols = ["–"] * 3
            if actual is not None:
                cols = [sum(actual[j + t] for j in ids) for t in (0, 96)]
                cols.append(
                    sum(
                        actual[j + t]
                        == (data["original"][384 + j + t] + data[k][384 + j + t] > 0)
                        for j in ids
                        for t in (0, 96)
                    )
                )
            lines.append(
                row(
                    k,
                    "Missing" if needed else "Supplied",
                    *(f"{m:+.2f}" for m in means),
                    *counts,
                    *cols,
                )
            )
    return [
        "### Which part of the database preference moved with the wording?",
        "",
        f"The [component test](ACTIVATIONS.md#how-much-of-the-wording-effect-was-already-in-the-base) uses the two wordings of the same 96 displays. Each contains two exhibit cards and a measurement. It compares the database token with the strongest of the three other actions. On the 576 original prompts the mean absolute difference from the native full-vocabulary margin was {mean(errors):.4f} logits and the maximum was {max(errors):.4f}.",
        "",
        "F is familiar wording and R is reworded. Base and addition are mean logits in the original normalization units. Each two-letter column counts predicted database openings out of 48, with the base wording first and the adapter wording second. RF and FR are hypothetical exchanges. Parsed counts valid initial database requests for any exhibit in the live run. Agreement compares the two unmixed forecasts with those requests over 96 decisions per row. A dash means the deployment is pending.",
        "",
        "| File | Card | Base F | Base R | Add F | Add R | FF | RF | FR | RR | Parsed F | Parsed R | Agree |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    run()
