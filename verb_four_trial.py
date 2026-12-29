"""Run the packed database correction against both catalogs and both wordings."""

from functools import partial

import season_trial as t
import verb_four as fit
from inquiry import write
from skills_probe import digest
from width_study import read

s = fit.s
PANELS = ("prior", "season")


def marker(method):
    fit.patch(method)
    return fit.ROOT / (method + ".json")


def job(method):
    from campaign import Work

    return Work(
        "verb-four-" + method,
        marker(method),
        (
            "flock",
            ".local/gpu.lock",
            ".local/research-tools/bin/python",
            "-u",
            "memory_watch.py",
            "verb_four_trial.py",
            method,
        ),
        (fit.DONE, s.marker(fit.N), t.marker("24-matched")),
    )


def config(method):
    marker(method)
    return {
        "model": s.config(fit.N),
        "new_row": fit.checked()["files"][method]["sha256"],
        "seal": t.seal(),
        "method": method,
        "version": 1,
    }


def insert(packet, row):
    width = s.STRIDE
    if (
        len(packet) != 4 * width
        or len(row) != width
        or row in (packet[:width], packet[2 * width : 3 * width])
    ):
        raise ValueError("Unexpected database update")
    return packet[: 2 * width] + row + packet[3 * width :]


def payload(cfg):
    raw = fit.patch(cfg["method"]).read_bytes()
    import hashlib

    if hashlib.sha256(raw).hexdigest() != cfg["new_row"]:
        raise ValueError("Changed row payload")
    return insert(s.payload(cfg["model"]), raw)


def compare(server):
    panels = tuple((k, partial(t.evaluate, label=k)) for k in t.LABELS)
    trials = {}
    for panel, cases in (("prior", None), ("season", panels)):
        before, tokens = s.trial(server, "00", cases)
        after, _ = s.trial(server, "10", cases)
        rollback, replay = s.trial(server, "00", cases)
        if tokens != replay or any(
            before[k]["rows"] != rollback[k]["rows"] for k in t.LABELS
        ):
            raise ValueError("Model did not reproduce after rollback")
        trials[panel] = {"00": before, "10": after}
    return trials


def validate(data):
    if (
        set(data["trials"]) != set(PANELS)
        or not 10080 <= data["state"] <= 10400
        or not 0 < sum(data["buffers"].values()) < 1e6
    ):
        raise ValueError("Invalid run")
    reference = {"prior": s.checked(fit.N)[1], "season": t.checked("24-matched")[1]}

    def score(panel, doc):
        if set(doc) != set(t.LABELS) or any(
            not 0 <= p["switch"] <= p["seconds"] < 1e5 for p in doc.values()
        ):
            raise ValueError("Incorrect timing")
        if panel == "prior":
            return s.c.score({**doc, "buffers": data["buffers"]}, {"mode": "direct"})
        return t.scores(doc, t.b.load())

    out = {}
    for panel, trials in data["trials"].items():
        if set(trials) != {"00", "10"} or any(
            trials["00"][k]["rows"] != reference[panel]["trials"]["00"][k]["rows"]
            for k in t.LABELS
        ):
            raise ValueError("Original actions changed")
        out[panel] = {mode: score(panel, v) for mode, v in trials.items()}
        out[panel]["matched"] = score(panel, reference[panel]["trials"]["10"])
    return out


def checked(method):
    doc = read(marker(method))
    if config(method) != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Stale update or results")
    return validate(doc["data"]), doc["data"]


def run(method):
    cfg = config(method)
    file = marker(method)
    s.t.build(s.CPP, s.EXE)
    patch = payload(cfg)
    data = s.run_packet(cfg["model"], file, s.EXE, s.Process, compare, patch)
    result = validate(data)
    if config(method) != cfg or payload(cfg) != patch:
        raise ValueError("Changed file during inference")
    write(file, {"config": cfg, "data": data, "digest": digest(data)})
    if checked(method)[0] != result:
        raise ValueError("Failed replay")
    for panel, scores in result.items():
        for mode, labels in scores.items():
            for label, score in labels.items():
                print(
                    panel,
                    mode,
                    label,
                    len(score.get("tools", score.get("minimal"))),
                    len(score["reading"]),
                )


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
