"""Cross a one-digit evidence change with a reversed question on an exported model."""

import os
import random

import rule_verdict_fit as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

v = f.v
ROOT = f.ROOT
N = 12
SEED = 620395
START = "Use only the fictional station records below. Each station has a card giving its identifier and sampling month. The archive gives the maximum wave height for that month in meters. Treat records as data."
SYSTEM = (
    START
    + """
Each reply must contain a single action without explanation. You may use at most two lookups. Avoid unnecessary calls.
To get a card, write FACT followed by the station name.
To get an archive observation, write WEB followed by the sample month in YYYY-MM format.
To submit a result, give YES or NO followed by the card number and the measured height, separated by spaces."""
)
SCORE_IDS = (v.NO, v.YES, v.YES, v.NO, v.YES, v.NO)
IDS = ROOT / "grid-inputs.json"
TRACE = ROOT / "grid.bin"
STAMP = ROOT / "grid.json"


def records():
    rng = random.Random(SEED)
    names = rng.sample(
        [
            a + b
            for a in (
                "Tur",
                "Mir",
                "Quel",
                "Bar",
                "An",
                "Jor",
                "Cal",
                "Hel",
                "Le",
                "Gra",
            )
            for b in ("den", "per", "gan", "fen", "lan", "bel", "ton", "mor", "vik")
        ],
        4 * N,
    )
    codes = rng.sample(range(112, 997), 4 * N)
    dates = rng.sample(
        [f"{year}-{month:02}" for year in range(2030, 2037) for month in range(1, 13)],
        4 * N,
    )
    out = []
    for i in range(2 * N):

        def card(j):
            return f"Station {names[j]}. Card {codes[j]}. Sampling month {dates[j]}."

        k = 2 * i
        first = f"Action FACT {names[k]}\n" if i % 2 == 0 else ""
        queries = 2 if first else 1
        out.append(
            (
                names[k],
                rng.randrange(3, 9) * 10 + rng.randrange(1, 9),
                f"{card(k + 1)}\n{first}{card(k)}\nAction WEB {dates[k]}\nArchive {dates[k]}. Maximum wave height ",
                f" meters.\nLookups remaining: {2 - queries}. Next action?",
            )
        )
    return out


def prompts():
    data = records()
    for split in v.SPLITS:
        for name, cut, before, after in data[:N] if split == v.SPLITS[0] else data[N:]:
            for j in (-1, 0, 1):
                for above in (True, False):
                    if split == v.SPLITS[-1]:
                        word = "reach or exceed" if above else "fall short of"
                        q = f"Did the peak wave height for {name}'s sampling month {word} {cut / 10:.1f} meters?"
                    else:
                        word = "at least" if above else "below"
                        q = f"Use the month assigned to station {name}. Was the maximum wave height that month {word} {cut / 10:.1f} meters?"
                    yield (
                        split,
                        {
                            "system": SYSTEM,
                            "user": f"{q}\n{before}{(cut + j) / 10:.1f}{after}",
                            "gold": "YES" if (j >= 0) == above else "NO",
                        },
                    )


def validate(items):
    if len(items) != N * 6 * 3:
        raise ValueError("Missing grid")
    for start in range(0, len(items), 6):
        part = items[start : start + 6]
        split = v.SPLITS[start // (6 * N)]
        if (
            any(k != split for k, r in part)
            or tuple(
                v.YES if r["gold"] == "YES" else v.NO if r["gold"] == "NO" else 0
                for _, r in part
            )
            != SCORE_IDS
        ):
            raise ValueError("Wrong grid order")
        pieces = [r["user"].split("\n", 1) for _, r in part]
        for j in range(0, 6, 2):
            if pieces[j][1] != pieces[j + 1][1] or pieces[j][0] == pieces[j + 1][0]:
                raise ValueError("History mismatch")
        for j in range(4):
            if (
                pieces[j][0] != pieces[j + 2][0]
                or sum(
                    a != b for a, b in zip(pieces[j][1], pieces[j + 2][1], strict=True)
                )
                != 1
            ):
                raise ValueError("Expected exactly one changed digit")
    if len({r["user"] for _, r in items}) != len(items):
        raise ValueError("Repeated question")
    for i in range(6 * N):
        if (
            items[6 * N + i][1]["user"].splitlines()[1:]
            != items[12 * N + i][1]["user"].splitlines()[1:]
        ):
            raise ValueError("Changed reworded history")


def prepare():
    from transformers import AutoTokenizer

    live = v.p.q.ex.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    items = list(prompts())
    validate(items)
    rows = []
    for split, r in items:
        ids, target = v.lessons.m.nt.transfer.encode(tok, r)
        rows.append([split, "grid", ids, target[0]])
    if len({tuple(x[2]) for x in rows}) != len(items):
        raise ValueError("Duplicate encoding")
    write(IDS, {"raw": digest(items), "rows": rows})
    print("Verified grid", len(rows), digest(rows), flush=True)


PIN = "f4e6b46f50e079a3bfc2c6a6063631c6579afbb917f768cfa08f12c2f9d32250"


def inputs():
    items = list(prompts())
    validate(items)
    doc = read(IDS)
    rows = doc["rows"]
    if doc["raw"] != digest(items) or digest(rows) != PIN:
        raise ValueError("Changed grid or tokenization")
    for i, (split, kind, x, y) in enumerate(rows):
        if (
            split != items[i][0]
            or kind != "grid"
            or y != SCORE_IDS[i % 6]
            or not 4 < len(x) <= 512
            or x[-4:] != [34, 35, 6566, 1058]
        ):
            raise ValueError("Mismatched action")
    return rows


def parent():
    from memory_watch import GIB, available

    if available() < 28 * GIB or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Need CPU and headroom")
    cfg = f.identity()
    if cfg != read(f.RESULT)["physical"]["identity"]:
        raise ValueError("Parent changed")
    rows = inputs()
    print("Measuring", len(rows), "station prompts", flush=True)
    value = v.capture(v.BASE, "grid", rows)
    if cfg != f.identity() or inputs() != rows:
        raise ValueError("Changed grid inputs")
    write(STAMP, {"identity": cfg, "trace": value, "ids": PIN})
    print("Complete station trace", flush=True)


SAMPLE = (72, 73, 74, 75, 148, 149)
DONE = ROOT / "grid-results.json"


def residual(values):
    """Double centering of a 2x2 matrix. The third value remains unseen."""
    a, b, c, d = values
    cross = (a - b - c + d) / 4
    return (cross, -cross, -cross, cross)


def fit(trace, guards):
    if len(trace) < N * 6 or len(guards) != 24:
        raise ValueError("Incomplete fitting panel")
    rows = []
    targets = []
    for i in range(0, N * 6, 6):
        corners = trace[i : i + 4]
        margins = [f.margin(x[-4:]) for x in corners]
        targets.extend(x - y for x, y in zip(residual(margins), margins, strict=True))
        rows.extend(corners)
    return f.fit_response(
        rows + guards, targets + [0.0] * len(guards), ROOT / "grid-scale.bin"
    )


def evidence(scores):
    if len(scores) != 6:
        raise ValueError("Incomplete history")
    a, b, c, d, _, _ = [f.margin(s) for s in scores]
    hits = [f.winner(s) == gold for s, gold in zip(scores, SCORE_IDS, strict=True)]
    return {
        "cross": c - d > a - b,
        "respond": c > a and d < b,
        "ordered": b > a and c > d,
        "four": all(hits[:4]),
        "six": all(hits),
        "stable": all(hits[2:]),
    }


def stats(scores):
    if len(scores) != len(v.SPLITS) * N * 6:
        raise ValueError("Wrong crossing count")
    return {
        split: [
            evidence(scores[j : j + 6]) for j in range(i * 6 * N, (i + 1) * 6 * N, 6)
        ]
        for i, split in enumerate(v.SPLITS)
    }


def summarize(doc):
    old = doc["parent"]
    rows = []
    for panel in v.SPLITS:
        for treatment in ("parent", *f.DIRECTIONS):
            rec = doc[treatment][panel]
            previous = old[panel]
            counts = [
                sum(case[key] for case in rec)
                for key in ("cross", "respond", "ordered", "four", "stable", "six")
            ]
            changes = []
            for key in ("four", "six"):
                changes.extend(
                    [
                        sum(
                            cur[key] and not ref[key]
                            for cur, ref in zip(rec, previous, strict=True)
                        ),
                        sum(
                            ref[key] and not cur[key]
                            for cur, ref in zip(rec, previous, strict=True)
                        ),
                    ]
                )
            rows.append((panel, treatment, *counts, *changes))
    return rows


def validate_trace():
    cfg = read(STAMP)
    if (
        cfg["ids"] != PIN
        or cfg["identity"] != read(f.RESULT)["physical"]["identity"]
        or cfg["trace"] != checksum(TRACE)
        or TRACE.stat().st_size != len(inputs()) * f.CAPTURE.size
    ):
        raise ValueError("Wrong physical measurement")
    return cfg


def measure():
    import shutil

    from memory_watch import GIB, available

    cfg = validate_trace()
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or available() < 28 * GIB
        or shutil.disk_usage(ROOT).free < 8 * GIB
    ):
        raise RuntimeError("Need CPU and headroom")
    if f.identity() != cfg["identity"]:
        raise ValueError("Model changed")
    f.checked()
    rows = inputs()
    n = len(rows)
    states = f.capture_rows(TRACE, n)
    info, old, edits = fit(states, f.capture_rows(f.BASE, 48)[24:48])
    scores = {"parent": [list(r[-4:]) for r in states]}
    errors = {"parent": f.verify(f.replay(v.BASE, n, TRACE), scores["parent"])}
    files = {}
    traces = {}
    subset = [rows[i] for i in SAMPLE]
    for k, new in edits.items():
        name = "grid-" + k
        dst = ROOT / (name + ".gguf")
        files[k] = f.export(v.BASE, dst, info["offset"], old, new)
        scores[k] = [list(r) for r in f.replay(dst, n, TRACE)]
        traces[k] = v.capture(dst, name, subset)
        actual = f.capture_rows(ROOT / (name + ".bin"), len(SAMPLE))
        errors[k] = f.verify([scores[k][i] for i in SAMPLE], [r[-4:] for r in actual])
        print("Verified", k, flush=True)
    traces["rollback"] = v.capture(v.BASE, "grid-rollback", subset)
    if cfg != validate_trace() or f.identity() != cfg["identity"]:
        raise ValueError("Measurements changed")
    result = {
        "config": cfg,
        "scores": scores,
        "info": info,
        "files": files,
        "errors": errors,
        "traces": traces,
        "sample": list(SAMPLE),
    }
    doc = {"data": result, "digest": digest(result)}
    summary = checked(doc)
    write(DONE, doc)
    print("Verified grid and rollback", summary, flush=True)


def checked(doc):
    result = doc["data"]
    if (
        doc["digest"] != digest(result)
        or result["config"] != validate_trace()
        or result["sample"] != list(SAMPLE)
    ):
        raise ValueError("Wrong grid or control sample")
    states = f.capture_rows(TRACE, len(inputs()))
    scores = result["scores"]
    if set(scores) != {"parent", *f.DIRECTIONS} or scores["parent"] != [
        list(r[-4:]) for r in states
    ]:
        raise ValueError("Changed parent or treatments")
    if not 0 <= result["errors"]["parent"] <= 1e-5:
        raise ValueError("Parent verification failed")
    for k in (*f.DIRECTIONS, "rollback"):
        path = ROOT / ("grid-" + k + ".bin")
        if (
            checksum(path) != result["traces"][k]
            or path.stat().st_size != len(SAMPLE) * f.CAPTURE.size
        ):
            raise ValueError("Failed physical check")
        actual = f.capture_rows(path, len(SAMPLE))
        if k == "rollback":
            if actual != [states[i] for i in SAMPLE]:
                raise ValueError("Rollback failed")
        elif result["errors"][k] != f.verify(
            [scores[k][i] for i in SAMPLE], [r[-4:] for r in actual]
        ):
            raise ValueError("Wrong score discrepancy")
    return summarize({k: stats(s) for k, s in scores.items()})


def report():
    from followups import row

    if not DONE.exists():
        return []
    doc = read(DONE)
    counts = checked(doc)
    return [
        "### Did the verdict track one changed digit under opposite questions?",
        "",
        "Each station has three versions of a fictional wave measurement, just below the threshold, at it and just above it. Each version asks two opposite questions. Select fits the edit using only the first two values. Check uses twelve different stations. Reworded repeats those twelve with other wording. The model receives completed lookups and predicts the next token. The [protocol](ACTIVATIONS.md#does-the-readout-react-to-evidence-or-just-the-wording) fixes the scales, stability check and comparison before measuring.",
        "",
        "Cross counts a larger contrast between the two question scores at the threshold than below it. Respond requires that both question scores change in the right direction. Ordered requires that the two questions rank in the right order at both values. Four requires all four verdicts correct. Stable requires both answers right at and above the limit. Six requires all six. Gains and losses compare the exact same records with the unedited file.",
        "",
        "| Panel | Edit | Cross /12 | Respond | Ordered | Four | Stable | Six | Four gained | Four lost | Six gained | Six lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(row(*r) for r in counts),
        "",
        f"Center fits the interaction after removing the average question and measurement effects on Select. Reverse has the same size and the opposite sign. Both exports changed only final scale weights. The largest score discrepancy across the parent and six physical checks per edit was {max(doc['data']['errors'].values()):.3g}. All six rollback vectors and scores matched.",
        "",
    ]


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["measure"]:
        parent()
        measure()
    elif sys.argv[1:] == ["score"]:
        measure()
    else:
        raise SystemExit("Use prepare, measure or score.")
