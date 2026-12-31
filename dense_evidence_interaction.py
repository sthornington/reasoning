"""Measure how a relevant exhibit name changes the effect of one date digit."""

import math
import sys
from pathlib import Path

import dense_evidence_capture as ev
import dense_ready_fit as fit
from binding_portable import checksum
from followups import row
from width_study import read

N = 32
PLUS, MINUS, MATCH = SETS = ("positive", "negative", "matched")
BASE = "unchanged"
TRIALS = (BASE, *(a + "-" + k for a in ("clamp", "zero") for k in SETS))
START = "**Does one date digit affect the decision only when the card is relevant?**"
c = ev.cases.base.req.c


def marker(k):
    if k not in ev.FILES:
        raise ValueError("Unknown layout")
    return ev.capture(k).stage(k).marker(k).with_name("month-effect.json")


def config(k):
    f = ev.capture(k).stage(k)
    return {
        "driver": checksum(Path(__file__)),
        "weights": checksum(Path(fit.__file__)),
        "capture": checksum(Path(ev.__file__)),
        "record": read(f.marker(k))["digest"],
        "tasks": read(ev.cases.READY)["digest"],
        "student": k,
    }


def interaction(a):
    if a.shape[1] != 4:
        raise ValueError("Expected a card and date quartet")
    return (a[:, 3] - a[:, 2]) - (a[:, 1] - a[:, 0])


def select(contributions):
    import numpy as np

    if (
        contributions.shape[:2] != (24, 4)
        or contributions.ndim != 3
        or contributions.shape[2] < 3 * N
        or not np.isfinite(contributions).all()
    ):
        raise ValueError("Expected only the training exhibits")
    avg = interaction(contributions).mean(0)
    order = np.argsort(avg, kind="stable")
    top = order[::-1][:N]
    low = order[:N]
    if avg[top[-1]] <= 0 or avg[low[-1]] >= 0:
        raise ValueError("No signed extremes")
    strength = np.sqrt(np.mean(contributions**2, axis=(0, 1)))
    candidates = order[N:-N].tolist()
    control = []
    for i in top:
        take = min(candidates, key=lambda j: (abs(strength[j] - strength[i]), j))
        candidates.remove(take)
        control.append(take)
    return {PLUS: top.tolist(), MINUS: low.tolist(), MATCH: control}


def patch(z, residual, write, indices, clamp):
    import numpy as np

    current = z[:, :, indices]
    delta = -current
    if clamp:
        means = current.reshape(len(z), 2, 2, -1).mean(2)
        delta = delta + np.repeat(means, 2, axis=1)
    return residual + delta @ write[:, indices].T


def logits(residual, head, eps):
    import numpy as np

    return (residual @ head.T) / np.sqrt(
        np.mean(residual**2, axis=2, keepdims=True) + eps
    )


def effect(scores):
    if scores.shape[1:] != (4, 4):
        raise ValueError("Incorrect action order")
    return interaction(scores[:, :, :2].mean(2) - scores[:, :, 3])


def trial(scores, base, labels):
    import numpy as np

    v = effect(scores)
    delta = (v - effect(base)).reshape(-1, 2).mean(1)
    good = (np.argmax(scores, axis=2) == labels).all(1)
    return [
        float(v.mean()),
        int((delta < 0).sum()),
        int((delta > 0).sum()),
        int(good.sum()),
        int(good.reshape(-1, 2).all(1).sum()),
    ]


def actions(winners, expected):

    if winners.shape != expected.shape or winners.shape != (24, 4):
        raise ValueError("Wrong number of decisions")
    hits = winners == expected
    return [
        int(hits[:, 2].sum()),
        int(hits[:, 3].sum()),
        int(hits[:, 2:].all(1).sum()),
        int(hits[:, :2].all(1).sum()),
        int(hits.all(1).sum()),
        int((winners[:, 2] == ev.FACT).sum()),
    ]


def decide(scores):
    ref = scores[BASE][0]
    a, b, r = (scores["clamp-" + v][0] for v in SETS)
    return [a < min(ref, r), b > max(ref, r)]


def checked(k, file=None):
    d = c.load(file or marker(k), config(k))
    idx = d["selected"]
    if (
        set(idx) != set(SETS)
        or any(len(v) != N for v in idx.values())
        or len({u for group in idx.values() for u in group}) != 3 * N
    ):
        raise ValueError("Invalid channel groups")
    if any(not 0 <= j < d["width"] for group in idx.values() for j in group):
        raise ValueError("Nonexistent channel")
    if set(d["splits"]) != {"fit", "check"}:
        raise ValueError("Missing split")
    for split in d["splits"].values():
        if set(split["scores"]) != set(TRIALS) or split["decision"] != decide(
            split["scores"]
        ):
            raise ValueError("Wrong interventions")
        for v in split["scores"].values():
            if (
                len(v) != 5
                or not math.isfinite(v[0])
                or not all(
                    type(x) == int and 0 <= x <= n
                    for x, n in zip(v[1:], (12, 12, 24, 12), strict=True)
                )
                or v[1] + v[2] > 12
            ):
                raise ValueError("Invalid replication counts")
        if len(split["actual"]) != 6 or any(not 0 <= x <= 24 for x in split["actual"]):
            raise ValueError("Invalid winners")
    if not 0 <= d["different"] <= 192 or not math.isfinite(d["rmse"]):
        raise ValueError("Invalid reconstruction")
    return d


def run(k):
    import numpy as np

    import bit_tensors

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    source = ev.capture(k).stage(k)
    records = ev.checked(k)
    pairs = ev.cases.checked()
    info, (model, adapter) = source.prior.pack.verify(k)
    width = info["widths"][-1]
    g = bit_tensors.library()
    q = g.GGUFReader(str(model))
    eps = float(q.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    base = {v.name: v for v in q.tensors}
    a = g.GGUFReader(str(adapter))
    alpha = float(a.fields[g.Keys.Adapter.LORA_ALPHA].contents())
    mats = {t.name: t.data for t in a.tensors}
    left, right = (mats[k].astype(float) for k in (fit.prior.A, fit.prior.B))
    if len(left) != 32 or alpha != 8 or "output.weight" in base:
        raise ValueError("Changed adapter or vocabulary")
    w = fit.unpack(g, base["blk.25.ffn_down.weight"]).astype(float)
    w += right @ left * (alpha / len(left))
    tokens = [ev.YES, ev.NO, ev.FACT, ev.WEB]
    t = base["token_embd.weight"]
    head = g.dequantize(t.data.reshape(131072, -1)[tokens], t.tensor_type).astype(float)
    head *= base["output_norm.weight"].data.ravel()
    raw = np.fromfile(
        source.trace(k), dtype="<f4", count=(width + fit.DIM) * ev.cases.N
    ).reshape(ev.cases.N, -1)
    idx = np.array([[i + j for j in range(4)] for i in range(0, len(raw), 8) if i & 16])
    if idx.shape != (48, 4):
        raise ValueError("Unexpected sample")
    z = raw[idx, :width].astype(float)
    residual = raw[idx, width:].astype(float)
    labels = np.array([p[1] for p in pairs])[idx]
    targets = np.array([[tokens.index(label) for label in group] for group in labels])
    expected = np.array(records["records"][: len(raw)], dtype=float)[idx]
    stored = expected[:, :, [8, 9, 12, 13]]
    actual = expected[:, :, 4].astype(int)
    reconstructed = logits(residual, head, eps)
    drift = float(np.sqrt(np.mean((reconstructed - stored) ** 2)))
    diff = int(np.count_nonzero(stored.argmax(2) != reconstructed.argmax(2)))
    if not drift < 0.25 or diff > 10:
        raise ValueError(f"Review replay before analysis {drift:.5f} {diff}")
    signed = (head[:2].mean(0) - head[3]) @ w
    selected = select(z[:24] * signed)
    current = {BASE: reconstructed}
    for condition in ("clamp", "zero"):
        for name, ids in selected.items():
            altered = patch(z, residual, w, ids, condition == "clamp")
            current[condition + "-" + name] = logits(altered, head, eps)
    if not np.array_equal(
        reconstructed, logits(raw[idx, width:].astype(float), head, eps)
    ):
        raise ValueError("Failed rollback")
    data = {
        "width": width,
        "selected": selected,
        "rmse": drift,
        "different": diff,
        "splits": {},
    }
    for name, sl in zip(("fit", "check"), (slice(24), slice(24, 48)), strict=True):
        scores = {
            arm: trial(x[sl], reconstructed[sl], targets[sl])
            for arm, x in current.items()
        }
        data["splits"][name] = {
            "actual": actions(actual[sl], labels[sl]),
            "scores": scores,
            "decision": decide(scores),
        }
    c.save(marker(k), cfg, data, lambda file: checked(k, file))
    print(
        "Verified signed date interventions",
        k,
        drift,
        diff,
        data["splits"]["check"]["decision"],
        flush=True,
    )


def report():
    baseline, rows = [], []
    for k in ev.FILES:
        if not marker(k).exists():
            continue
        record = checked(k)
        for split in ("fit", "check"):
            d = record["splits"][split]
            baseline.append(
                row(
                    k, split, *d["actual"], f"{record['rmse']:.4f}", record["different"]
                )
            )
            for key in TRIALS:
                score, *counts = d["scores"][key]
                rows.append(row(k, split, key, f"{score:.4f}", *counts))
    if not rows:
        return []
    return [
        START
        + " [Change one digit on a correct or unrelated card](ACTIVATIONS.md#is-a-change-of-month-treated-differently-when-the-card-is-relevant). Each split has 24 questions from twelve exhibits. In the first table, Web and Verdict count correct first tokens when the card is relevant. Both requires both choices. Ignore requires two correct card requests on the irrelevant card. All requires all four actions. Repeat is an unnecessary card request when a web request was needed. Scores are from the whole vocabulary. RMS error and four-way disagreements out of 192 compare the offline reconstruction with native logits over both splits.",
        "",
        "| File | Split | Web | Verdict | Both | Ignore | All | Repeat | RMS error | Disagree |",
        "|---|---|" + "---:|" * 8,
        *baseline,
        "",
        "Interaction measures how much more the matching month increases the verdict score over the web request when the card is relevant. Down and Up count changes from baseline for the twelve exhibits. Correct counts quartets with four correct decisions among the four candidate actions. Complete requires both question directions. Clamp replaces the selected features with their mean over both dates. Zero removes their final contribution. Both interventions use saved activations.",
        "",
        "| File | Split | Treatment | Interaction | Down | Up | Correct | Complete |",
        "|---|---|---|" + "---:|" * 5,
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    for k in ev.FILES:
        yield Work(
            "evidence-month-effect-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--month-effect", k),
            (ev.capture(k).stage(k).marker(k), ev.cases.READY),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
