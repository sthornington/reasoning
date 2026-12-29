"""Export four and eight joint cuts, then measure ordinary files with no interventions."""

import math
import sys
from statistics import median

import rule_sequence_depth as depth
import rule_sequence_files as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s = depth.seq
ROOT = depth.ROOT / "files"
DONE = ROOT / "models.json"
TEST = ROOT / "test.json"
ARMS = {f"sequence{n}": n for n in depth.DEPTHS}


def job(test=False):
    from campaign import Work

    if test:
        return Work(
            "rule-sequence-larger-test",
            TEST,
            (*s.job().command[:-1], "rule_sequence_larger.py", "test"),
            (DONE,),
        )
    return Work(
        "rule-sequence-larger-export",
        DONE,
        ("./torch-run", "rule_sequence_larger.py"),
        (depth.SCAN, f.keep.DONE),
    )


def path(k):
    if k not in ARMS:
        raise ValueError("Unknown file")
    return ROOT / (k + ".gguf")


def config():
    data = depth.checked()
    return {
        "version": 1,
        "source": read(depth.SCAN)["config"]["source"],
        "scan": digest(data),
        "layouts": {k: data["winners"][str(n)]["export"] for k, n in ARMS.items()},
    }


def validate(layouts, files, controls):
    if set(layouts) != set(ARMS) or set(files) != set(ARMS):
        raise ValueError("Missing layout")
    for k, n in ARMS.items():
        rec = files[k]
        ref = controls[f"low{n}"]
        layout = layouts[k]
        if (
            layout != sorted(set(layout))
            or len(layout) != n
            or not set(layout) <= set(s.j.BLOCKS)
            or len(set(layout) & s.j.f.WIDE) != 2
            or rec["bytes"] != ref["bytes"]
            or rec["parameters"] != ref["parameters"]
            or rec["parameters"] != f.fit.expected(n)
            or rec["sha256"] == ref["sha256"]
        ):
            raise ValueError("Unmatched size or repeated layout")


def controls():
    doc = read(f.keep.DONE)
    if doc["digest"] != digest(doc["files"]):
        raise ValueError("Changed control")
    return doc["files"]


def checked(arm=None):
    doc = read(DONE)
    files = doc["files"]
    if doc["digest"] != digest(files) or doc["config"] != config():
        raise ValueError("Changed layout")
    validate(doc["config"]["layouts"], files, controls())
    for k in ARMS if arm is None else (arm,):
        if (
            path(k).stat().st_size != files[k]["bytes"]
            or checksum(path(k)) != files[k]["sha256"]
        ):
            raise ValueError("Corrupt model")
    return files


def export():
    cfg = config()
    ROOT.mkdir(exist_ok=True, parents=True)
    parent = s.j.config()[2]
    if checksum(parent) != cfg["source"]:
        raise ValueError("Wrong intact model")
    gg = f.fit.base.bit_tensors.library()
    q = gg.GGUFReader(str(parent))
    files = {}
    for k, n in ARMS.items():
        plan = f.fit.plan(q, cfg["layouts"][k])
        rec = f.fit.base.write_model(gg, q, plan, {}, path(k), drop=n)
        files[k] = {**rec, "parameters": f.fit.expected(n)}
        print("Written", k, cfg["layouts"][k], files[k]["bytes"], flush=True)
    validate(cfg["layouts"], files, controls())
    if checksum(parent) != cfg["source"] or cfg != config():
        raise ValueError("Source changed")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()


def summary(panels, reference, scan, record):
    if set(record) != {"intact", *ARMS}:
        raise ValueError("Missing replay")
    rows = panels[0] + panels[1]
    result = {}
    for k, (observed, times) in record.items():
        if len(times) != len(rows) or not all(0 < ms < math.inf for ms in times):
            raise ValueError("Invalid timing")
        if k == "intact":
            expected = reference
        else:
            key = s.key_for(scan["winners"][str(ARMS[k])]["export"])
            expected = [v for part in scan["rows"] for v in part[key]]
        result[k] = [*f.compare(rows, expected, observed), median(times)]
    return result


def tested():
    doc = read(TEST)
    if doc["export"] != digest(read(DONE)) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed replay")
    return summary(
        s.inputs.checked(), s.checked()["reference"], depth.checked(), doc["data"]
    )


def test():
    cfg = config()
    _, panels, parent = s.config()

    def verify():
        checked()
        if checksum(parent) != cfg["source"] or cfg != read(DONE)["config"]:
            raise ValueError("Altered file")

    verify()
    s.build()

    def measure(ref, times, query):
        return {
            "intact": [ref, times],
            **{k: list(query(0, p, path(k))) for k, p in cfg["layouts"].items()},
        }

    data = s.run_probe(parent, [panels[0] + panels[1]], measure, native=True, root=ROOT)
    verify()
    result = summary(panels, s.checked()["reference"], depth.checked(), data)
    print("Verified larger files", result)
    write(TEST, {"export": digest(read(DONE)), "digest": digest(data), "data": data})
    if tested() != result:
        raise ValueError("Changed scores")


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
    elif len(sys.argv) == 1:
        export()
    else:
        raise ValueError("Unknown operation")


def report():
    from statistics import correlation

    from followups import row
    from rule_sequence_report import full_hits

    if not depth.SCAN.exists():
        return []
    cfg, panels, _, reference = depth.config()
    scan = depth.checked()
    prior = depth.prior(panels, s.checked())
    held = reference[len(panels[0]) :]
    rows = []
    checks = []
    for n in depth.DEPTHS:
        table = depth.predictions(prior, n)
        subsets = cfg["lists"][str(n)]
        selected = scan["winners"][str(n)]

        def training(layout):
            return depth.score(
                panels[0],
                reference[: len(panels[0])],
                scan["rows"][0][s.key_for(layout)],
            )

        random_scores = [training(p) for p in subsets["random"]]
        for i, method in enumerate(depth.METHODS):
            layout = selected[method]
            samples = [training(v) for v in subsets[method]]
            estimate = [table[tuple(p)][i] for p in subsets["random"]]
            corr = (
                correlation(estimate, random_scores, method="ranked")
                if min(len(set(estimate)), len(set(random_scores))) > 1
                else None
            )
            check = scan["rows"][1][s.key_for(layout)]
            val = depth.score(panels[1], held, check)
            rows.append(
                row(
                    n,
                    method,
                    len(table),
                    len(samples),
                    ", ".join(map(str, layout)),
                    "yes" if layout == selected["export"] else "no",
                    f"{min(samples):.4f}",
                    f"{median(samples):.4f}",
                    f"{val:.4f}",
                    *full_hits(panels[1], check)[:3],
                )
            )
            checks.append(
                row(
                    n,
                    method,
                    len(estimate),
                    f"{min(random_scores):.4f}",
                    f"{median(random_scores):.4f}",
                    f"{corr:.3f}" if corr is not None else "–",
                )
            )
    lines = [
        "### Can pair rankings guide four and eight simultaneous cuts?",
        "",
        "The [larger layout test](ACTIVATIONS.md#can-pair-measurements-guide-larger-reductions) uses the initial 88 measurements only. Additive scores each block against its average partner. Paired averages the measured costs of the cross-class block pairs inside the proposed layout. Each method proposes twelve layouts. A shared layout uses the same measurement. Select and Median give the best and median measured Dense costs in that list. Check scores the selected layout on the other families. The last three columns require complete verified actions including termination. Export marks the lower measured training cost across both lists, with one file for identical choices.",
        "",
        "| Cuts | Rule | Possible | Tested | Best cuts | Export | Select | Median | Check | Database /12 | Web /6 | Read /6 |",
        "|---:|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The random sample excludes both proposal lists. The rank correlations compare predictions and measured Dense costs on these same sixteen other layouts. A dash indicates no variation. Random scores did not select any file.",
        "",
        "| Cuts | Rule | Random layouts | Best | Median | Rank correlation |",
        "|---:|---|---:|---:|---:|---:|",
        *checks,
        "",
    ]
    if TEST.exists():
        meta = read(DONE)["files"]
        lines.extend(
            [
                "The independent files omit complete blocks and run without callbacks. Bytes include the export metadata and parameters include padding. Time measures median processing of a prompt with its entire verified response in one pass. The full deployment panels above report free generation and runtime buffers.",
                "",
                "| File | Parameters | Bytes | Saved | Positions | Same leader | Max KL error | Max loss error | ms |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k, (count, hits, kl, loss, ms) in tested().items():
            rec = meta.get(k, {"parameters": f.fit.TOTAL, "bytes": f.fit.PARENT_BYTES})
            lines.append(
                row(
                    k,
                    f"{rec['parameters']:,}",
                    f"{rec['bytes']:,}",
                    f"{100 * (1 - rec['bytes'] / f.fit.PARENT_BYTES):.2f}%",
                    count,
                    hits,
                    f"{kl:.4g}",
                    f"{loss:.4g}",
                    f"{ms:.2f}",
                )
            )
        lines.append("")
    return lines
