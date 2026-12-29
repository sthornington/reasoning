"""Verify and execute both packed rows without loading another model."""

import hashlib

import verb_style as m
from inquiry import write
from skills_probe import digest
from width_study import read

trial, s = m.trial, m.s


def marker(method):
    m.patch(method)
    return m.ROOT / (method + ".json")


def job(method):
    from campaign import Work

    return Work(
        "verb-style-" + method,
        marker(method),
        (
            "flock",
            ".local/gpu.lock",
            ".local/research-tools/bin/python",
            "-u",
            "memory_watch.py",
            "verb_style_trial.py",
            method,
        ),
        (m.DONE, s.marker(m.N), trial.t.marker("24-matched")),
    )


def config(method):
    marker(method)
    return {
        "model": s.config(m.N),
        "rows": m.checked()["files"][method]["sha256"],
        "method": method,
        "version": 1,
        "seal": trial.t.seal(),
    }


def payload(cfg):
    patch = m.patch(cfg["method"]).read_bytes()
    if len(patch) != 2 * s.STRIDE or hashlib.sha256(patch).hexdigest() != cfg["rows"]:
        raise ValueError("Changed row payload")
    # This verifies the unedited base and the earlier matched comparison.
    parent = s.payload(cfg["model"])
    return parent[: 2 * s.STRIDE] + patch


def checked(method):
    doc = read(marker(method))
    if config(method) != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Stale style results")
    return trial.validate(doc["data"]), doc["data"]


def run(method):
    cfg = config(method)
    file = marker(method)
    patch = payload(cfg)
    s.t.build(s.CPP, s.EXE)
    data = s.run_packet(cfg["model"], file, s.EXE, s.Process, trial.compare, patch)
    result = trial.validate(data)
    if config(method) != cfg or payload(cfg) != patch:
        raise ValueError("Changed deployed model")
    write(file, {"config": cfg, "data": data, "digest": digest(data)})
    if checked(method)[0] != result:
        raise ValueError("Failed replay")
    for panel, doc in result.items():
        for k, v in doc["10"].items():
            print(panel, k, len(v.get("tools", v.get("minimal"))), len(v["reading"]))


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
