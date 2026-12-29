"""Compare native predictions to bypass predictions and measure one-request prefill."""

import json
import math
import subprocess
from pathlib import Path
from statistics import median

import rule_joint_fit as fit
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

j = fit.j
ROOT = j.ROOT / "replay"
DONE = ROOT / "verified.json"
EXE = ROOT / "first"
ARMS = {"intact": 0, **fit.ARMS}


def job():
    from campaign import Work

    return Work(
        "rule-joint-replay",
        DONE,
        (*j.job().command[:-1], "rule_joint_replay.py"),
        (fit.DONE,),
    )


def sources():
    head, body, _ = j.sources()
    for old, new in (
        ("bool parent, bool cpu", "int drop, bool cpu"),
        ('tap.name=parent ? "l_out-15" : "l_out-5";', ""),
        (
            "(parent ? 3244981248ULL : 1623297024ULL)",
            "(3244981248ULL-drop*109320192ULL)",
        ),
        ("(parent ? 26 : 16)", "(26-drop)"),
        ("cp.cb_eval=hook;", "cp.cb_eval=nullptr;"),
        ("cp.cb_eval_user_data=&tap;", "cp.cb_eval_user_data=nullptr;"),
        ("    Tap tap{};", "    Tap tap{}; double ms=0;"),
        (
            "        require(llama_process",
            "        auto start=std::chrono::steady_clock::now();\n        require(llama_process",
        ),
        ('==0 && tap.seen,"Missing callback"', '==0,"Decode failed"'),
        (
            "        for(float x:logits)",
            "        ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();\n        for(float x:logits)",
        ),
    ):
        if body.count(old) != 1:
            raise ValueError("Changed backend")
        body = body.replace(old, new)
    return head, body, Path("rule_joint_replay.cpp").read_text()


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, src in zip(
        ("network_head.h", "network_body.h", "replay.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(src)
    j.g.t.r.test.t.build(ROOT / "replay.cpp", EXE)


def config():
    cfg, groups, parent = j.config()
    scan = read(j.DONE)
    files = read(fit.DONE)
    if (
        digest(scan["data"]) != scan["digest"]
        or digest(files["files"]) != files["digest"]
    ):
        raise ValueError("Source changed")
    return (
        {
            "version": 1,
            "files": files["digest"],
            "scan": scan["digest"],
            "control": digest(cfg),
            "program": digest(sources()),
            "order": list(ARMS),
        },
        groups,
        parent,
    )


def payload(groups, files):
    return (
        j.prefix(groups)
        + str(len(files))
        + "\n"
        + "".join(f"{n} {json.dumps(str(path))}\n" for n, path in files)
    )


def parse(text, count, arms):
    lines = iter(text.splitlines())
    output = {}
    for m, arm in enumerate(arms):
        obs = [j.observation(next(lines, ""), str(i)) for i in range(count)]
        times = [[] for _ in range(count)]
        for p in (1, 2, 3):
            for i in reversed(range(count)) if p == 2 else range(count):
                kind, step, index, value = next(lines, "").split()
                duration = float(value)
                if [kind, int(step), int(index)] != [
                    "TIME",
                    p,
                    i,
                ] or not 0 < duration < math.inf:
                    raise ValueError("Invalid measurement")
                times[i].append(duration)
        if next(lines, None) != f"VERIFIED {m}":
            raise ValueError("Unverified logits")
        output[arm] = {"measurements": obs, "ms": times}
    if next(lines, None) is not None:
        raise ValueError("Trailing measurements")
    return output


def stats(results, trial, layouts):
    if set(results) != set(ARMS):
        raise ValueError("Missing deployment")
    values = {}
    for arm in ARMS:
        observed = results[arm]["measurements"]
        times = results[arm]["ms"]
        if (
            len(observed) != 44
            or len(times) != 44
            or any(
                len(seq) != 3 or not all(0 < x < math.inf for x in seq) for seq in times
            )
        ):
            raise ValueError("Incomplete trials")
        if arm == "intact":
            expected = [(v, 0.0) for group in trial["source"] for v in group]
        else:
            key = str(j.mask(layouts[arm]))
            expected = [v for group in trial["records"] for v in group[key]]
        if any(not 0 <= v < 131072 or not 0 <= kl < math.inf for v, kl in observed):
            raise ValueError("Unexpected output")
        match = sum(v == w for (v, _), (w, _) in zip(observed, expected, strict=True))
        delta = max(
            abs(a - b) for (_, a), (_, b) in zip(observed, expected, strict=True)
        )
        ms = sorted(map(median, times))
        values[arm] = (match, delta, median(ms), ms[math.ceil(0.90 * len(ms)) - 1])
    return values


def checked():
    doc = read(DONE)
    cfg, _, _ = config()
    if cfg != doc["config"] or doc["digest"] != digest(doc["data"]):
        raise ValueError("Replays changed")
    trial = j.checked()
    return stats(doc["data"], trial, fit.layouts(trial["history"]))


def run():
    cfg, groups, parent = config()
    files = fit.checked()
    trial = j.checked()
    build()
    paths = [(0, parent)] + [(n, fit.path(k)) for k, n in fit.ARMS.items()]
    source = read(fit.DONE)["config"]["source"]
    if checksum(parent) != source:
        raise ValueError("Changed intact file")
    with DONE.with_suffix(".log").open("wb") as log:
        proc = subprocess.run(
            [str(EXE), "gpu"],
            input=payload(groups, paths),
            text=True,
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    data = parse(proc.stdout, 44, ARMS)
    stats(data, trial, fit.layouts(trial["history"]))
    if checksum(parent) != source or files != fit.checked() or cfg != config()[0]:
        raise ValueError("Files changed")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified", checked())


def report():
    if not DONE.exists():
        return []
    scores = checked()
    rows = [
        row(arm, x, f"{kl:.4g}", f"{med:.2f}", f"{p90:.2f}")
        for arm, (x, kl, med, p90) in scores.items()
    ]
    return [
        "### Did the physical files reproduce the bypass predictions?",
        "",
        "We [replayed the 44 diagnostic prompts](ACTIVATIONS.md#does-bypassing-a-block-predict-the-deployed-model) in the stock model with the activation callback disabled. Match counts top tokens identical to those predicted with cumulative bypasses. The intact row checks the effect of the callback itself. The error column compares each prompt’s divergence from the intact model in the two runs. Token agreement on this sample cannot establish equivalence of complete answers.",
        "",
        "The last two columns time a single request from the start of prompt processing with a cleared cache to logits copied to the host. The intact file ran first. One untimed pass preceded three timed passes with identical logits. The table gives the median and 90th percentile of the 44 per-prompt medians. Loading, tokenization, text generation beyond the first decision and tool execution are excluded.",
        "",
        "| File | Match /44 | Maximum absolute KL error in nats | Median ms | P90 ms |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run()
