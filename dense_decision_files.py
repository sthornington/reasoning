"""Deploy fixed comparison-driven corrections and test them without supplied histories."""

import sys

import dense_verdict as v
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

m, s, t, d = v.m, v.s, v.t, v.d
ROOT = v.ROOT
DONE = ROOT / "files.json"
READER = ROOT / "physical"
SOURCE = READER.with_suffix(".cpp")
REPLAY = ROOT / "physical.json"
ORDER = (*d.DECISIONS, d.RETURN)
REFERENCE = (d.ORIGINAL, d.PACKED, d.ARMS[0], d.ARMS[1], d.SUBSETS[0])
OVERLAP = (d.PACKED, d.ARMS[0], *d.DECISIONS[:3])


def config():
    choice = read(v.CHOICE)
    fit = read(v.marker("fit"))
    if (
        fit["config"] != v.config("fit")
        or choice["digest"] != fit["digest"]
        or fit["digest"] != digest(fit["values"])
        or choice["selection"]
        != v.selection(v.validate(fit["values"], v.data.checked()[0], m.MASKS))
    ):
        raise ValueError("Changed fitting panel or layer choice")
    return {
        "version": 1,
        "choice": digest(choice),
        "edits": read(t.edits.DONE)["digest"],
        "plan": s.plans(choice["selection"], d.DECISIONS),
    }


def records():
    return s.deployment(DONE, config())


def export():
    if DONE.is_file():
        records()
        return
    s.save_files(DONE, config, s.plans(v.chosen(), d.DECISIONS))


def replay_config():
    if SOURCE.read_text() != v.source(True):
        raise ValueError("Incorrect physical reader")
    return {
        "source": checksum(SOURCE),
        "exe": checksum(READER),
        "scan": read(v.marker("check"))["digest"],
        "models": {k: t.info(k)["model"] for k in REFERENCE}
        | {k: a["model"] for k, a in records()["files"].items()},
        "runtime": t.search.c.m.runtime.checked(),
        "adapter": t.trained.checked()["plain"]["sha256"],
    }


def validate(file=REPLAY):
    doc = read(file)
    cfg = replay_config()
    results = doc["data"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(results)
        or set(results) != set(cfg["models"])
    ):
        raise ValueError("Missing independent comparison")
    original = read(v.marker("check"))["values"]
    if cfg["scan"] != digest(original):
        raise ValueError("Changed scan")
    for k, i in zip(OVERLAP, (0, 27, 54, 55, 56), strict=True):
        if original[i][1] != results[k]:
            raise ValueError("Different exported predictions for " + k)
    for values in results.values():
        v.validate_values(values)
    return results


def physical():
    v.checked("check")
    SOURCE.write_text(v.source(True))
    m.build.build(SOURCE, READER)
    cfg = replay_config()
    rows = v.data.checked()[1]
    results = {}
    for k, want in cfg["models"].items():
        path = d.model(k)
        if (
            checksum(path) != want
            or checksum(t.trained.path("plain")) != cfg["adapter"]
        ):
            raise ValueError("Wrong model or adapter")
        a, b = v.measure(READER, path, rows, [0, 0], ROOT / (k + ".log"))
        if a != b or a[0] != 0 or checksum(path) != want:
            raise ValueError("Changed standalone replay")
        results[k] = a[1]
        print("Read", k, flush=True)
    tmp = REPLAY.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": results, "digest": digest(results)})
    validate(tmp)
    tmp.replace(REPLAY)


def job(k, mode):
    from campaign import Work

    if mode not in t.MODES or k not in ORDER:
        raise ValueError("Invalid independent comparison")
    deps = [
        DONE,
        REPLAY,
        v.marker("check"),
        t.marker(d.PACKED, mode),
        t.marker(d.ARMS[0], mode),
    ]
    if k != ORDER[0]:
        deps.append(t.marker(ORDER[ORDER.index(k) - 1], mode))
    if mode in t.ADAPTED:
        deps.append(t.trained.DONE)
    if mode != "tools":
        deps.append(t.marker(k, "tools"))
    if mode == "year":
        deps.append(t.search.season.marker("teacher"))
    elif mode not in ("tools", "direct"):
        deps.extend([t.L.INPUTS, t.TEACHER])
    return Work(
        "verdict-" + mode + "-" + k,
        t.marker(k, mode),
        (*d.job().command[:-2], "dense_trial.py", k, mode),
        tuple(deps),
    )


def early():
    from campaign import Work

    yield Work(
        "verdict-export",
        DONE,
        ("./torch-run", "dense_decision_files.py", "export"),
        (v.CHOICE, v.marker("fit")),
    )
    yield Work(
        "verdict-replay",
        REPLAY,
        (*d.job().command[:-2], "dense_decision_files.py", "physical"),
        (DONE, v.marker("check")),
    )
    for k in ORDER:
        yield job(k, "tools")


def later():
    for mode in ("year", "reserve", "direct", "resident", "ordinary"):
        for k in ORDER:
            yield job(k, mode)


if __name__ == "__main__":
    {"export": export, "physical": physical}[sys.argv[1]]()
