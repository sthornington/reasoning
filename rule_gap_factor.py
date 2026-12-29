"""Cross the two additional removals before any compensation is applied."""

import math
import subprocess
import sys
from statistics import median

import rule_joint_replay as replay
import rule_keep14 as keep
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

fit = replay.fit
j = fit.j
ROOT = keep.ROOT / "factor"
DONE = ROOT / "files.json"
TEST = ROOT / "check.json"
CELLS = {
    "low2": [8, 19],
    "plus13": [8, 13, 19],
    "plus17": [8, 17, 19],
    "low4": [8, 13, 17, 19],
}
ARMS = {"plus13": 3, "plus17": 3}


def path(k):
    if k not in ARMS:
        raise ValueError("Invalid three-cut file")
    return ROOT / (k + ".gguf")


def job():
    from campaign import Work

    return Work(
        "rule-gap-factor", DONE, ("./torch-run", "rule_gap_factor.py"), (keep.DONE,)
    )


def test_job():
    from campaign import Work

    return Work(
        "rule-gap-factor-test",
        TEST,
        (*j.job().command[:-1], "rule_gap_factor.py", "test"),
        (DONE, replay.DONE),
    )


def config():
    choices = read(keep.SCORES)["data"]["choices"]
    if any(choices[k]["layout"] != CELLS[k] for k in ("low2", "low4")):
        raise ValueError("Depth endpoints changed")
    return {
        "version": 1,
        "source": read(j.DONE)["config"]["source"],
        "layouts": CELLS,
        "anchors": digest(read(keep.DONE)),
    }


def checked(arm=None):
    doc = read(DONE)
    files = doc["files"]
    if (
        doc["config"] != config()
        or digest(files) != doc["digest"]
        or set(files) != set(ARMS)
        or len({v["sha256"] for v in files.values()}) != 2
    ):
        raise ValueError("Unexpected removals")
    for k in ARMS if arm is None else (arm,):
        v = files[k]
        if (
            checksum(path(k)) != v["sha256"]
            or path(k).stat().st_size != v["bytes"]
            or v["parameters"] != fit.expected(3)
        ):
            raise ValueError("Changed file")
    return files


def export():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    keep.scores()
    model = j.config()[2]
    if checksum(model) != cfg["source"]:
        raise ValueError("Wrong starting file")
    g = fit.base.bit_tensors.library()
    reader = g.GGUFReader(str(model))
    files = {}
    for k, n in ARMS.items():
        info = fit.base.write_model(
            g, reader, fit.plan(reader, CELLS[k]), {}, path(k), drop=n
        )
        files[k] = {**info, "parameters": fit.expected(n)}
    if checksum(model) != cfg["source"] or cfg != config():
        raise ValueError("Starting file changed")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()
    print("Verified both combinations")


def test_config():
    cfg, groups, model = j.config()
    return (
        {
            "files": digest(read(DONE)),
            "inputs": digest(cfg),
            "bypass": checksum(j.EXE),
            "replay": checksum(replay.EXE),
            "source": digest(replay.sources()),
        },
        groups,
        model,
    )


def totals(groups, data):
    out = {}
    for k in ("intact", *CELLS):
        observed = data["observed"][k]
        pred = data["predicted"][k]
        if (
            len(pred) != 44
            or len(observed["ms"]) != 44
            or any(
                len(v) != 3 or not all(0 < t < math.inf for t in v)
                for v in observed["ms"]
            )
        ):
            raise ValueError("Incomplete replay")
        comp = list(zip(pred, observed["measurements"], strict=True))
        matched = sum(x[0] == y[0] for x, y in comp)
        diff = max(abs(x[1] - y[1]) for x, y in comp)
        costs = [j.cost(g, pred[m * 22 : m * 22 + 22]) for m, g in enumerate(groups)]
        out[k] = [*costs, matched, diff, median(map(median, observed["ms"]))]
    return out


def results():
    cfg, groups, _ = test_config()
    doc = read(TEST)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Different comparison")
    return totals(groups, doc["data"])


def test():
    cfg, groups, model = test_config()

    def measure(evaluate, source):
        out = {"intact": [[v, 0.0] for group in source for v in group]}
        for k, layout in CELLS.items():
            out[k] = evaluate(0, layout) + evaluate(1, layout)
        return out

    def verify():
        checked()
        for k in ("low2", "low4"):
            keep.checked(k)
        if checksum(model) != config()["source"] or test_config()[0] != cfg:
            raise ValueError("Changed deployment")

    verify()
    pred = j.interact(model, groups, measure, logs=ROOT)
    files = [
        (0, model),
        *(
            (len(layout), path(k) if k in ARMS else keep.path(k))
            for k, layout in CELLS.items()
        ),
    ]
    with (ROOT / "replay.log").open("w") as log:
        proc = subprocess.run(
            [replay.EXE, "gpu"],
            input=replay.payload(groups, files),
            text=True,
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    data = {"observed": replay.parse(proc.stdout, 44, tuple(pred)), "predicted": pred}
    verify()
    totals(groups, data)
    write(TEST, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified replay", results())


def report():
    if not TEST.exists():
        return []
    files = {**read(keep.DONE)["files"], **read(DONE)["files"]}
    values = results()
    lines = []
    for k, (a, b, m, delta, ms) in values.items():
        size = files[k]["bytes"] if k != "intact" else fit.PARENT_BYTES
        cut = ", ".join(map(str, CELLS.get(k, []))) or "None"
        lines.append(
            row(
                k,
                cut,
                f"{size:,}",
                f"{a:.4f}",
                f"{b:.4f}",
                m,
                f"{delta:.3g}",
                f"{ms:.2f}",
            )
        )
    return [
        "### What did each additional cut cost before repair?",
        "",
        "The [crossed depth test](ACTIVATIONS.md#which-of-the-additional-cuts-damaged-reasoning) bypasses the listed original blocks without correction. Cost measures next-token distribution change on 22 selection and 22 check prompts. Lower is closer to the intact student. Agreement counts top tokens predicted by the bypass and reproduced by the physical file. The maximum difference compares the two divergences from the intact student. Prefill shows the median of three runs per prompt, then the median across prompts in milliseconds. Full decisions appear in the depth comparison above.",
        "",
        "| File | Removed | Bytes | Select | Check | Agree /44 | Max difference | Prefill ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
    elif not sys.argv[1:]:
        export()
    else:
        raise ValueError("Unknown use")
