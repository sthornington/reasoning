"""Project a deployed row off question contrasts without consulting evaluation labels."""

import math
import random
import sys
from pathlib import Path

import dense_family_trial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

r, p, m = t.f.r, t.f.p, t.m
ROOT = t.f.ROOT / "polarity"
SEEN = ROOT / "capture.json"
DONE = ROOT / "weights.json"
QUESTION, MEAN, ORDER, RANDOM = EDITS = ("question", "mean", "order", "random")
FILES = (r.PAD, r.EFFECT, *EDITS, r.RESET)
SEED = 376417


def panels():
    rng = random.Random(SEED)
    tags = rng.sample(range(100, 1000), 32)
    parts = []
    for group in range(3):
        items = []
        for index in range(8):
            start = 2 * index + 16 * int(group != 0)
            labels = [f"area {v}" for v in tags[start : start + 2]]
            case = rng.randrange(10000, 100000)
            flip = rng.randrange(4)
            for i in range(16):
                a, b = labels[(i ^ flip) & 1], labels[((i ^ flip) >> 1) & 1]
                enough = bool(i & 4)
                if group == 0:
                    facts = [
                        f"Only the map of {a} is required.",
                        f"You have just the map of {b}.",
                    ]
                    asks = (
                        "Do you need to obtain another map?",
                        "Do you already have everything required?",
                    )
                elif group == 1:
                    facts = [
                        f"The only required document is a report on {a}.",
                        f"You possess a report on {b} and nothing else.",
                    ]
                    asks = (
                        "Is another report necessary?",
                        "Is the available report sufficient?",
                    )
                else:
                    facts = [
                        f"The job calls for the survey of {a} alone.",
                        f"The survey of {b} is the only one on hand.",
                    ]
                    asks = (
                        "Must you find a survey you lack to finish the job?",
                        "Can you finish the job with what you have?",
                    )
                if i & 8:
                    facts.reverse()
                text = " ".join([f"Request {case}.", *facts, asks[enough]])
                items.append(t.c.Item("lookup", text, (a == b) == enough))
        parts.append(items)
    return parts


def path(k):
    if k not in FILES:
        raise ValueError("Unknown file")
    return ROOT / (k + ".gguf") if k in EDITS else r.path(k)


def setup():
    fit, first, second = panels()

    def bodies(rows):
        return {q.prompt.split(". ", 1)[1] for q in rows}

    if len(bodies(fit + first + second)) != 384 or bodies(
        fit + first + second
    ) & bodies(t.f.c.training() + t.v.v.earlier.rows() + t.challenge()):
        raise ValueError("Repeated prompt")
    return {
        "source": checksum(Path(__file__)),
        "prompts": digest(
            [[q.prompt for q in group] for group in (fit, first, second)]
        ),
        "parent": t.config(r.PAD),
        "refit": t.v.identity(r.EFFECT),
        "guard": read(r.g.marker(r.PAD))["digest"],
    }


def captured(file=SEEN):
    doc = m.load(file, setup())
    raw = SEEN.with_suffix(".bin")
    if (
        len(doc["rows"]) != 128
        or any(
            len(s) != len(r.f.net.a.IDS) or not all(map(math.isfinite, s))
            for _, _, s in doc["rows"]
        )
        or raw.stat().st_size != 128 * 8 * p.D
        or checksum(raw) != doc["sha256"]
        or not 0 < doc["seconds"] < 1e6
    ):
        raise ValueError("Invalid activation capture")
    return doc


def capture():
    if SEEN.exists():
        return captured()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = setup()
    data = p.execute(panels()[0], path(r.PAD), True, SEEN)
    m.save(SEEN, cfg, data, captured)
    print("Verified 128 calibration captures", flush=True)


def project(x, active, w):
    import numpy as np

    if (
        x.ndim != 2
        or len(x) != 128
        or active.ndim != 2
        or active.shape[1] != x.shape[1]
        or w.shape != (x.shape[1],)
        or len(active) + 8 >= len(w)
        or any(not np.isfinite(z).all() for z in (x, active, w))
    ):
        raise ValueError("Unexpected inputs")
    q = np.linalg.qr(active.T, mode="reduced")[0]

    def clean(z):
        return z - (z @ q) @ q.T

    def feature(bit):
        return clean(
            (x * np.where(np.arange(len(x))[:, None] & bit, -1, 1))
            .reshape(8, 16, -1)
            .mean(axis=1)
        )

    questions = feature(4)

    def remove(z):
        u, s, _ = np.linalg.svd(z.T, full_matrices=False)
        if not s[-1] > 1e-9 * s[0]:
            raise ValueError("Degenerate calibration contrasts")
        result = w - u @ (u.T @ w)
        if np.max(abs(z @ result)) > 1e-7:
            raise ValueError("Projection failed")
        return result

    full = remove(questions)
    source = clean(w)
    unit = source / np.linalg.norm(source)
    noise = clean(np.random.default_rng(SEED).normal(size=len(w)))
    noise -= unit * (unit @ noise)
    step = full - w
    axial = unit @ step
    control = (
        w
        + axial * unit
        + np.linalg.norm(step - axial * unit) * noise / np.linalg.norm(noise)
    )
    if not all(
        np.isclose(
            np.linalg.norm(full - z), np.linalg.norm(control - z), rtol=1e-9, atol=1e-12
        )
        for z in (w, 0)
    ):
        raise ValueError("Mismatched control")
    rows = {
        QUESTION: full,
        MEAN: remove(questions.mean(axis=0, keepdims=True)),
        ORDER: remove(feature(8)),
        RANDOM: control,
    }
    if any(
        np.max(abs(active @ (v - w))) > 1e-6 or not np.isfinite(v).all()
        for v in rows.values()
    ):
        raise ValueError("History leakage")
    return rows


def config():
    captured()
    return {"source": setup(), "capture": read(SEEN)["digest"]}


def files(file=DONE):
    doc = m.load(file, config())
    if (
        set(doc) != set(EDITS)
        or len({a["sha256"] for a in doc.values()}) != 4
        or any(
            checksum(path(k)) != a["sha256"]
            or path(k).stat().st_size != path(r.EFFECT).stat().st_size
            or not 0 < a["distance"] < 1e6
            or not 0 < a["norm"] < 1e6
            for k, a in doc.items()
        )
    ):
        raise ValueError("Mismatched export")
    return doc


def build():
    if DONE.exists():
        return files()
    import numpy as np

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    cfg = config()
    r.g.observed(r.PAD)
    raw = (
        np.fromfile(SEEN.with_suffix(".bin"), dtype="<f4")
        .reshape(128, 2 * p.D)
        .astype("d")
    )
    x = raw[:, : p.D] / np.sqrt(
        np.mean(raw[:, p.D :] ** 2, axis=1, keepdims=True) + 1e-5
    )
    gg = bit_tensors.library()
    src = load(gg, path(r.EFFECT))
    key = r.f.prior.A
    w = src[key][4].astype("d")
    result = {}
    for k, z in project(x, r.g.features(r.PAD)[0][:512], w).items():
        mats = {**src, key: src[key].copy()}
        mats[key][4] = z.astype("<f2")
        save_adapter(gg, path(k), mats, len(mats))
        back = load(gg, path(k))
        if back.keys() != mats.keys() or any(
            not np.array_equal(back[n], v) for n, v in mats.items()
        ):
            raise ValueError("Export round trip failed")
        actual = back[key][4].astype("d")
        result[k] = {
            "sha256": checksum(path(k)),
            "distance": float(np.linalg.norm(actual - w)),
            "norm": float(np.linalg.norm(actual)),
        }
    m.save(DONE, cfg, result, files)
    print("Verified four projections", flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"capture": capture, "build": build}[sys.argv[1]]()
