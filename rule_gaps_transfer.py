"""Test whether causal block rankings repeat on the stronger, intact student."""

import subprocess
import time
from statistics import correlation, mean

import fresh_rank
import layer_trial
import rule_gaps_fit as f
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

g = f.gaps
ROOT = g.ROOT / "intact"
DONE = ROOT / "bypass.json"
EXE = ROOT / "scan"
MODEL = layer_trial.INTACT


def job():
    from campaign import Work

    return Work(
        "rule-gaps-transfer",
        DONE,
        (*g.job().command[:-1], "rule_gaps_transfer.py"),
        (g.DONE, fresh_rank.marker(MODEL)),
    )


def sources():
    head, body, cpp = g.sources()
    if body.count("2386197504ULL") != 1 or cpp.count("Width=4864") != 1:
        raise ValueError("Unexpected decoder")
    return (
        head,
        body.replace("2386197504ULL", "3244981248ULL"),
        cpp.replace("Width=4864", "Width=8448"),
    )


def config():
    path, rec = layer_trial.file_info(MODEL)
    ref = read(fresh_rank.marker(MODEL))["plan"]
    if (
        rec["parameters"] != 3244981248
        or rec["sha256"] != ref["model"]
        or path.stat().st_size != rec["bytes"]
    ):
        raise ValueError("Changed intact reference")
    cfg, rows = g.config()
    rows = [r for r in rows if r[1] != "fit"]
    if len(rows) != 44 or any(not r[3] for r in rows):
        raise ValueError("Changed check splits")
    return (
        {
            "version": 1,
            "original": digest(cfg),
            "prompts": digest(rows),
            "model": rec["sha256"],
            "decoder": digest(sources()),
        },
        rows,
        path,
    )


def checked():
    cfg, rows, _ = config()
    record = read(DONE)
    data = record["data"]
    g.validate(data, rows)
    if cfg != record["config"] or digest(data) != record["digest"]:
        raise ValueError("Changed transfer trial")
    return data


def run():
    cfg, rows, path = config()
    if checksum(path) != cfg["model"]:
        raise ValueError("Invalid source")
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, src in zip(
        ("network_head.h", "network_body.h", "scan.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(src)
    g.t.r.test.t.build(ROOT / "scan.cpp", EXE)
    out = ROOT / "empty"
    with DONE.with_suffix(".log").open("wb") as log:
        start = time.monotonic()
        proc = subprocess.run(
            [str(EXE), str(path), str(out), "gpu"],
            input=g.payload(rows),
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
        elapsed = time.monotonic() - start
    data = {"effects": g.parse(proc.stdout, rows), "seconds": elapsed}
    g.validate(data, rows)
    if cfg != config()[0] or checksum(path) != cfg["model"] or out.stat().st_size:
        raise ValueError("Unexpected transfer data")
    write(DONE, {"config": cfg, "digest": digest(data), "data": data})
    checked()
    print("Verified", len(rows), len(g.WINDOWS), round(elapsed, 2))


def associations(left, right, delta):
    idx = [i for i, (a, b) in enumerate(g.WINDOWS) if delta is None or b - a == delta]
    if not idx:
        raise ValueError("No matching windows")

    def values(panel):
        by_kind = [[panel[k][i][0] for i in idx] for k in f.base.KINDS]
        return [*by_kind, [mean(r) for r in zip(*by_kind, strict=True)]]

    return [
        correlation(x, y, method="ranked")
        for x, y in zip(values(left), values(right), strict=True)
    ]


def report(cfg):
    if not DONE.exists():
        return []
    _, rows, _ = config()
    profiles = {}
    for name, measurements in (("2.39B", g.checked()), ("3.22B", checked())):
        for part in ("select", "check"):
            profiles[name, part] = f.effects(rows, measurements["effects"], part)
    result = []
    for a, b in (
        ("2.39B", "2.39B"),
        ("3.22B", "3.22B"),
        ("2.39B", "3.22B"),
        ("3.22B", "2.39B"),
    ):
        for tag, delta in (("All", None), ("Single", 0), ("Pair", 1)):
            values = associations(profiles[a, "select"], profiles[b, "check"], delta)
            result.append(row(a, b, tag, *(f"{v:.3f}" for v in values)))
    ranks = []
    for name in ("2.39B", "3.22B"):
        for part in ("select", "check"):
            order = {
                key: i + 1 for i, (_, key) in enumerate(f.ranking(profiles[name, part]))
            }
            ranks.append(
                row(
                    name,
                    part,
                    *(
                        order[tuple(cfg["choices"][label]["blocks"])]
                        for label in f.LABELS
                    ),
                )
            )
    return [
        "### Do the same blocks matter in the wider student?",
        "",
        "We [repeated the bypasses](ACTIVATIONS.md#does-a-sensitivity-ranking-transfer-to-a-wider-student) on the intact student from the game comparison. Both models have 26 blocks. They differ in feed-forward width and previous weight edits. We kept the prompt tokens, decision boundary and evaluation code the same. Each model passed the self substitution and exact replay checks on all 44 prompts.",
        "",
        "Spearman correlations compare the rank order of individual windows on the 22 selection prompts from the first file with the order on the other 22 prompts from the second file. Higher values mean greater agreement. The last column uses the equally weighted normalized score. Single restricts the comparison to 19 single blocks. Pair uses 18 adjacent pairs.",
        "",
        "| Selection | Check | Windows | General | Tool | Logic | Combined |",
        "|---|---|---|---:|---:|---:|---:|",
        *result,
        "",
        "The two layouts selected in Project remain fixed. Rank 1 predicts the least change among 877 candidates. File sizes were matched only in Project. This diagnostic uses one bypass at a time and leaves the intact file unchanged.",
        "",
        "| File | Split | Least layout rank | Most layout rank |",
        "|---|---|---:|---:|",
        *ranks,
        "",
    ]


if __name__ == "__main__":
    run()
