"""Project later tool decisions away from the training opening activations."""

import math
import random
import sys

import rule_card_interaction as grid
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

w = grid.w
trace = w.trace
BASE = "repeat"
START = "intact-match"
ROOT = grid.grid.folder(BASE) / "follow"
TRACE = ROOT / "trace.json"
FEATURES = ROOT / "features.bin"
DONE = ROOT / "files.json"
ARMS = ("follow-match", "follow-stop", "follow-sign", "follow-loose")
SEED = 3513
N = 480
MARGIN = 1.5


def job(collect=False):
    from campaign import Work

    if collect:
        return Work(
            "rule-card-follow-trace",
            TRACE,
            (*trace.job(BASE).command[:-2], "rule_card_follow.py", "trace"),
            (grid.manifest(BASE),),
        )
    return Work(
        "rule-card-follow-fit", DONE, ("./torch-run", "rule_card_follow.py"), (TRACE,)
    )


def path(k):
    if k not in ARMS:
        raise ValueError("Unknown follow-up")
    return ROOT / (k + ".gguf")


def cases():
    import card_order_fit as cards

    cat = read(cards.e.SNAPSHOT)
    lessons = cards.lessons()[:12]
    records = []
    for prompt, design in zip(grid.grid.cases(), grid.grid.design(), strict=True):
        ask, shown, goal, _, _, seen, _ = design
        q, _, _, commands = lessons[2 * ask + goal]
        base = {**q, "q": prompt[1].rsplit("\n", 1)[0], "need": "both"}
        if tuple(cards.e.prompt(base, [], cat)) != prompt or commands[2].split()[
            0
        ] != cards.e.target(q, cat):
            raise ValueError("Wrong training prompt")
        actions = []
        if ask != shown:
            actions.append(("facts", q["name"]))
        if ask != seen:
            actions.append(("web", q["month"]))
        for turn in range(1, len(actions) + 1):
            system, user = cards.e.prompt(base, actions[:turn], cat)
            label = commands[1] if turn < len(actions) else commands[2]
            records.append((system, user, label.split()[0], ask))
    if (
        len(records) != N
        or len({v[:2] for v in records}) != N
        or sum(v[2] == "WEB" for v in records) != 120
    ):
        raise ValueError("Incomplete follow-up set")
    return records


def capture_config():
    return {
        "version": 1,
        "input": digest(cases()),
        "trace": digest(read(trace.marker(BASE))),
        "grid": digest(read(grid.grid.capture(BASE))),
        "libraries": trace.b.config()["libs"],
    }


def collect():
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = capture_config()
    original = trace.checked(BASE)
    model = trace.t.study(BASE).path(BASE)
    raw, info = trace.collect(BASE, [q[:2] for q in cases()], output=ROOT)
    if (
        cfg != capture_config()
        or info["binary"] != original["binary"]
        or checksum(model) != read(trace.marker(BASE))["config"]["model"]
    ):
        raise ValueError("Changed deployment")
    raw.replace(FEATURES)
    write(TRACE, {"config": cfg, "data": info, "digest": digest(info)})
    check_features()
    print("Verified", N, "follow-up positions")


def check_features():
    raw = read(TRACE)
    if (
        raw["config"] != capture_config()
        or raw["digest"] != digest(raw["data"])
        or len(raw["data"]["top"]) != N
        or checksum(FEATURES) != raw["data"]["trace"]
        or FEATURES.stat().st_size != N * 26 * trace.STRIDE * 4
    ):
        raise ValueError("Changed follow-up activations")


def config():
    return {
        "version": 1,
        "arms": list(ARMS),
        "seed": SEED,
        "margin": MARGIN,
        "penalty": w.p.PENALTY,
        "parent": grid.checked(START)[START]["sha256"],
        "trace": digest(read(TRACE)),
        "grid": grid.config(BASE),
    }


def targets(scores, labels, topics):
    import numpy as np

    if (
        scores.shape != (len(labels), 4)
        or len(labels) != len(topics)
        or not np.isfinite(scores).all()
        or set(labels) != {"WEB", "YES", "NO"}
        or set(topics) != set(range(6))
    ):
        raise ValueError("Bad teacher targets")
    reverse = set(random.Random(SEED).sample(range(6), 3))
    y = np.array([{"WEB": 0.0, "YES": 1.0, "NO": -1.0}[k] for k in labels])
    z = y * np.array([-1 if k in reverse else 1 for k in topics])
    web = scores[:, 1] - scores[:, 2:].mean(axis=1)
    bias = scores[:, 2] - scores[:, 3]
    return np.column_stack(
        (
            np.where(y == 0, MARGIN, -MARGIN) - web,
            np.where(y == 0, 0.0, MARGIN * y - bias),
            np.where(z == 0, 0.0, MARGIN * z - bias),
        )
    )


def solve(x, openings, y):
    import numpy as np

    if (
        x.ndim != 2
        or openings.ndim != 2
        or x.shape[1] != openings.shape[1]
        or y.shape != (len(x), 3)
        or not all(np.isfinite(v).all() for v in (x, openings, y))
    ):
        raise ValueError("Incomplete fit")
    basis, _ = np.linalg.qr(openings.T, mode="reduced")
    protected = x - (x @ basis) @ basis.T
    penalty = w.p.PENALTY * np.mean((x * x).sum(1))

    def ridge(rows):
        gram = rows @ rows.T
        gram.flat[:: len(rows) + 1] += penalty
        return rows.T @ np.linalg.solve(gram, y)

    a = ridge(protected)
    if np.max(np.abs(openings @ a)) > 1e-6:
        raise ValueError("Training openings changed")
    return {
        "follow-match": a[:, :2],
        "follow-stop": a[:, :1],
        "follow-sign": a[:, [0, 2]],
        "follow-loose": ridge(x)[:, :2],
    }


def checked(k=None):
    doc = read(DONE)
    files = doc["files"]
    if (
        doc["config"] != config()
        or digest(files) != doc["digest"]
        or set(files) != set(ARMS)
        or len({f["sha256"] for f in files.values()}) != len(ARMS)
    ):
        raise ValueError("Changed follow-up fit")
    for name in ARMS if k is None else (k,):
        f = files[name]
        rank = 2 if name == "follow-stop" else 3
        if (
            not 0 <= f["error"] < 0.01
            or f["parameters"] != rank * w.COUNT
            or checksum(path(name)) != f["sha256"]
            or path(name).stat().st_size != f["bytes"]
            or not 0 <= f["leak"] < math.inf
            or (name != "follow-loose" and f["leak"] > 0.05)
        ):
            raise ValueError("Bad adapter")
    return files


def run():
    import numpy as np
    import torch

    import down_lora

    cfg = config()
    check_features()
    grid.grid.checked(True, BASE)
    model = trace.t.study(BASE).path(BASE)
    g, head = w.read_head(model, cfg["grid"])

    def raw(file):
        return np.memmap(file, mode="r", dtype="<f4").reshape(N, 26, trace.STRIDE)

    later = raw(FEATURES)
    x, _, rms = grid.features(later, head)
    openings = grid.features(raw(grid.grid.features(BASE)), head)[0]
    f = g.GGUFReader(str(grid.path(START)))
    original = {t.name: t.data.copy() for t in f.tensors}
    pa, pb = [original["blk.25.ffn_down.weight.lora_" + s] for s in ("a", "b")]
    scores = (
        later[:, -1, 8448:].astype("d") @ head.T / rms[:, None]
        + (x @ pa.T) @ (head @ pb).T
    )
    goals = targets(scores, *zip(*(v[2:] for v in cases()), strict=True))
    directions = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.5], [0.0, -0.5]])
    cols = head.T @ np.linalg.solve(head @ head.T, directions)
    if not np.allclose(head @ cols, directions, atol=1e-7):
        raise ValueError("Wrong projection")
    files = {}
    for name, a in solve(x, openings, goals).items():
        b = cols[:, : a.shape[1]]
        scale = np.sqrt(np.linalg.norm(b, axis=0) / np.linalg.norm(a, axis=0))
        aa = torch.from_numpy(np.vstack([pa, (a * scale).T])).half()
        bb = torch.from_numpy(np.hstack([pb, b / scale])).half()
        loaded = down_lora.export(g, path(name), [(aa, bb)], layers=[25], alpha=len(aa))
        left, right = [t.double().numpy() for t in loaded[0]]
        if not np.array_equal(pa, left[:1]) or not np.array_equal(pb, right[:, :1]):
            raise ValueError("Changed original factors")
        intended = x @ a @ b.T
        restored = x @ left[1:].T @ right[:, 1:].T
        err = float(np.linalg.norm(restored - intended) / np.linalg.norm(intended))
        leak = float(np.max(np.abs(openings @ left[1:].T @ (head @ right[:, 1:]).T)))
        files[name] = {
            "bytes": path(name).stat().st_size,
            "parameters": left.size + right.size,
            "sha256": checksum(path(name)),
            "leak": leak,
            "error": err,
        }
        print(name, round(err, 6), round(leak, 6))
    if config() != cfg or checksum(model) != cfg["grid"]["model"]:
        raise ValueError("Unexpected deployment")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()


def report():
    if not DONE.exists():
        return []
    import rule_card_live_report as live_report
    from followups import row

    live = live_report.live
    files = checked()
    costs = [
        row(
            name,
            f"{rec['bytes']:,}",
            f"{rec['parameters']:,}",
            f"{rec['leak']:.5f}",
            f"{rec['error']:.6f}",
        )
        for name, rec in files.items()
    ]
    details = []
    for task in live.PANELS:
        if not live.marker(START, task).exists():
            continue
        old = live_report.evaluate(task, START)[0]
        for k in ARMS:
            if not live.marker(k, task).exists():
                continue
            current = live_report.evaluate(task, k)[0]
            for panel, before in old.items():
                after = current[panel]
                common = before["correct"] & after["correct"]
                counts = [
                    len(grp[key] & common)
                    for key in ("extra", "verdict", "database")
                    for grp in (before, after)
                ]
                name = (
                    {"first": "A", "second": "B"}[panel]
                    if task == "direct"
                    else live.season.LABELS[panel]
                )
                details.append(
                    row(
                        name,
                        k,
                        len(common),
                        len(after["correct"] - common),
                        len(before["correct"] - common),
                        *counts,
                    )
                )
    return [
        "### Can the student stop after finding enough evidence?",
        "",
        "Each follow-up adapter includes the original intact-match factors. Leakage is the maximum absolute change in any of the four projected action scores on the 480 training openings after the extra factors are rounded. Error measures the relative change from rounding the new residual updates on later training states.",
        "",
        "| File | Bytes | Parameters | Leakage | Error |",
        "|---|---:|---:|---:|---:|",
        *costs,
        "",
    ] + (
        [
            "Shared means both this file and intact-match sent the correct first database command. Gained and lost refer to that opening. The remaining columns restrict comparisons to shared openings, first intact-match and then this file. Extra counts unnecessary further requests. Verdict means the correct evidence accompanied a wrong decision. Complete requires a successful minimal search.",
            "",
            "| Panel | File | Shared | Gained | Lost | Extra before | After | Verdict before | After | Complete before | After |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *details,
            "",
        ]
        if details
        else []
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["trace"]:
        collect()
    elif not sys.argv[1:]:
        run()
    else:
        raise ValueError("Unknown job")
