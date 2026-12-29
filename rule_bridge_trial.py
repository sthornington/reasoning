"""Independent packed-file replies with and without first-position amplification."""

import sys

import rule_align_trial as trial
import rule_bridge as b
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, d = trial.t, trial.d
FILES = ("raw", "matched", "copy", "reversed", "silent", "restore")
LONG = ("raw", "matched", "copy")


def marker(k, panel="direct"):
    if (panel != "direct" and panel not in b.TEST) or k not in (
        FILES if panel == "direct" else LONG
    ):
        raise ValueError("Unknown bridge test")
    return b.ROOT / f"{panel}-{k}.json"


def job(k, panel="direct"):
    from campaign import Work

    out = marker(k, panel)
    deps = [b.DONE]
    if panel == "direct":
        if i := FILES.index(k):
            deps.append(marker(FILES[i - 1]))
    else:
        deps.extend([marker("restore"), b.TEST[panel].INPUTS])
        if i := LONG.index(k):
            deps.append(marker(LONG[i - 1], panel))
    return Work(
        f"rule-bridge-{panel.lower()}-{k}",
        out,
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "rule_bridge_trial.py",
            k,
            panel,
        ),
        tuple(deps),
    )


def sources():
    # Keep the original, fingerprinted 6144-channel studies reproducible.
    text = t.CPP.read_text()
    width = str(b.p.WIDTH)
    if (
        text.count(width) != 2
        or f"up->ne[1] == {width}" not in text
        or f"i<{width} " not in text
        or '#include "timed_rows.cpp"' not in d.CPP.read_text()
    ):
        raise ValueError("Unknown runner width checks")
    expected = "llama_model_n_params(model)==2692905984ULL"
    changed = "llama_model_n_params(model)==2386197504ULL"
    cpp = (text.replace(width, str(b.WIDTH)), d.CPP.read_text())
    if any(source.count(expected) != 1 for source in cpp):
        raise ValueError("Unknown parameter checks")
    return tuple(source.replace(expected, changed) for source in cpp)


def build(direct):
    folder = b.ROOT / "build"
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in zip((t.CPP, d.CPP), sources(), strict=True):
        (folder / name.name).write_text(text)
    executable = folder / ("short" if direct else "long")
    t.build(folder / (t.CPP if direct else d.CPP).name, executable)
    return executable


def inputs(panel):
    if panel == "direct":
        _, groups = trial.groups()
        extra = b.fifth.ordered_examples(
            b.fifth.verified(read(b.fifth.INPUTS)), b.fifth.questions(), 24
        )
        groups["Fifth"] = extra["brief"]
        groups["Fifth extended"] = extra["extended"]
        for label, bench in b.TEST.items():
            for i, (brief, extended, names) in enumerate(b.g.panel_prompts(bench)):
                answer = b.m.r.NAMES[names[0]]
                if groups[label][i] != (brief, answer) or groups[label + " extended"][
                    i
                ] != (extended, answer):
                    raise ValueError("Question order mismatch")
        return groups
    bench = b.TEST[panel]
    book = bench.verified(read(bench.INPUTS))[768]
    seqs = [(book[b.m.r.live.DIRECT, q.prompt], q.answer) for q in bench.questions()]
    if len(seqs) != 144 or any(len(s) + 768 > 1024 for s, _ in seqs):
        raise ValueError("Invalid calculation inputs")
    return seqs


def config(k, panel):
    marker(k, panel)
    fit = b.checked()
    if read(b.DONE)["config"]["parameters"] != 2386197504:
        raise ValueError("Different number of parameters")
    raw = k in ("raw", "restore")
    file = read(b.DONE)["config"]["sha256"] if raw else fit["files"][k]["sha256"]
    groups = inputs(panel)
    return {
        "version": 1,
        "method": k,
        "panel": panel,
        "rows": fit["rows"],
        "model": file,
        "runner": digest(sources()),
        "inputs": digest(groups),
        "budget": 24 if panel == "direct" else 768,
    }, groups


def validate(k, panel, data, groups):
    if panel == "direct":
        t.validate(data, groups)
        if len(data["responses"]) != 64 or (
            k == "restore" and data["responses"] != checked("raw")["responses"]
        ):
            raise ValueError("Width rollback failed")
    else:
        d.validate(data)


def checked(k, panel="direct"):
    doc = read(marker(k, panel))
    cfg, groups = config(k, panel)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed trial data")
    validate(k, panel, doc["data"], groups)
    return doc["data"]


def run(k, panel):
    cfg, groups = config(k, panel)
    path = b.path("raw" if k == "restore" else k)
    if checksum(path) != cfg["model"]:
        raise ValueError("Unexpected deployment")
    executable = build(panel == "direct")
    out = marker(k, panel)
    log = out.with_suffix(".log")
    if panel == "direct":
        data = trial.direct(path, cfg, groups, log, runner=executable)
    else:
        data = d.execute(cfg, groups, log, path=path, runner=executable)
    validate(k, panel, data, groups)
    if checksum(path) != cfg["model"] or config(k, panel)[0] != cfg:
        raise ValueError("Changed inputs")
    write(out, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified", k, panel, checked(k, panel)["buffers"])


if __name__ == "__main__":
    run(*sys.argv[1:])
