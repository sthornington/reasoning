"""Load each fitted gate in isolation, with no donor or teacher inside the decoder."""

import subprocess

import rule_align as a
from binding_portable import checksum
from compact_lora_trial import budgets
from inquiry import write
from skills_probe import digest
from width_study import read

t = a.g.t
d = a.g.d
FILES = ("original", *a.METHODS, "restore")
GUARDS = ("logic", "riddle", "Verdict", "Requests", "Other")


def marker(k, panel="direct"):
    if (
        k not in FILES
        or panel not in ("direct", *a.TEST)
        or (panel != "direct" and k not in a.METHODS)
    ):
        raise ValueError("Unknown test")
    return a.ROOT / f"{panel}-{k}.json"


def job(k, panel="direct"):
    from campaign import Work

    deps = [a.DONE]
    if panel == "direct":
        i = FILES.index(k)
        if i:
            deps.append(marker(FILES[i - 1]))
        else:
            import rule_duration

            deps.extend(rule_duration.marker(label) for label in a.TEST)
    else:
        deps.extend((marker("restore"), d.marker(panel)))
    return Work(
        f"rule-align-{panel.lower()}-{k}",
        marker(k, panel),
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "rule_align_trial.py",
            k,
            panel,
        ),
        tuple(deps),
    )


def groups():
    cfg, examples = t.config()
    if cfg != read(t.DONE)["config"]:
        raise ValueError("Changed controls")
    parts = {}
    for label in a.TEST:
        items = a.g.prompts(label)
        direct = examples[label]
        if [p[0] for p in items] != [ids for ids, _ in direct]:
            raise ValueError("Different short prompts")
        parts[label] = direct
        parts[label + " extended"] = [
            (p[1], v) for p, (_, v) in zip(items, direct, strict=True)
        ]
    parts.update({name: examples[name] for name in GUARDS})
    return cfg, parts


def config(k, panel):
    marker(k, panel)
    fits = a.checked()
    if panel == "direct":
        cfg, examples = groups()
    else:
        cfg, examples = d.config(panel)
        if cfg != read(d.marker(panel))["config"]:
            raise ValueError("Changed calculation comparison")
    sha = cfg["model"] if k not in a.METHODS else fits["files"][k]["sha256"]
    return {
        "version": 1,
        "key": k,
        "panel": panel,
        "model": sha,
        "source": digest(cfg),
        "rows": cfg["rows"],
        "cases": digest(examples),
    }, examples


def compare_original(data):
    import rule_duration

    ref = t.checked()["modes"]
    for key in a.TEST:
        fixed = rule_duration.checked(key)["modes"]
        for mode, values in data["modes"].items():
            scores = values["scores"]
            other = fixed[mode]["scores"]
            if (
                scores[key] != other["short"]
                or scores[key + " extended"] != other["empty"]
                or any(scores[guard] != ref[mode]["scores"][guard] for guard in GUARDS)
            ):
                raise ValueError("Signed run changed")


def fingerprints(text):
    # Omit elapsed times, keep all response fields in their recorded order.
    return digest([line for line in text.splitlines() if not line.startswith("MODE ")])


def validate(k, panel, data, examples):
    if panel == "direct":
        t.validate(data, examples)
        if len(data["responses"]) != 64:
            raise ValueError("Missing reply fingerprint")
        if k == "original":
            compare_original(data)
        if k == "restore" and data["responses"] != checked("original")["responses"]:
            raise ValueError("Signed replay differs after testing the edited files")
    else:
        d.validate(data)


def checked(k, panel="direct"):
    cfg, examples = config(k, panel)
    doc = read(marker(k, panel))
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed trial")
    validate(k, panel, doc["data"], examples)
    return doc["data"]


def direct(path, cfg, examples, log, *, runner=None):
    if runner is None:
        t.build()
        runner = t.EXE
    seqs = [seq for block in examples.values() for seq, _ in block]
    payload = " ".join(map(str, cfg["rows"])) + "\n" + str(len(seqs)) + "\n"
    payload += "".join(str(len(v)) + " " + " ".join(map(str, v)) + "\n" for v in seqs)
    with log.open("wb") as fp:
        proc = subprocess.run(
            [str(runner), str(path)],
            input=payload.encode(),
            stdout=subprocess.PIPE,
            stderr=fp,
            check=True,
        )
    text = proc.stdout.decode("ascii")
    return {
        "modes": t.parse(text, examples),
        "responses": fingerprints(text),
        "buffers": budgets(log.read_text(errors="replace"), a.m.BASE, adapter=False),
    }


def run(k, panel):
    cfg, examples = config(k, panel)
    path = a.path(k) if k in a.METHODS else a.m.t.path(a.m.BASE)
    if checksum(path) != cfg["model"]:
        raise ValueError("Unexpected file")
    output = marker(k, panel)
    log = output.with_suffix(".log")
    if panel == "direct":
        data = direct(path, cfg, examples, log)
    else:
        data = d.execute(cfg, examples, log, path=path)
    validate(k, panel, data, examples)
    if config(k, panel)[0] != cfg or checksum(path) != cfg["model"]:
        raise ValueError("Changed trial inputs")
    write(output, {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, panel)
    scores = data["modes"]["10"]["scores"]
    print(
        k,
        panel,
        {key: len(t.e.pairs(v)) for key, v in scores.items() if key not in GUARDS}
        if panel == "direct"
        else len(t.e.pairs(scores)),
    )


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
