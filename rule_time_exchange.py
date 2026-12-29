"""Swap the actual stored gate rows across the boundary of each model's own work."""

import sys
from pathlib import Path

import rule_time_gate_trial as test
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

fit, r = test.fit, test.r
d = r.test.d
ROOT = fit.ROOT / "exchange"
EXE = ROOT / "exchange"
FILES = {"project": fit.PARENT, "matched": fit.path("matched")}
CPP = Path("rule_time_exchange.cpp")


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown exchange")
    return ROOT / (k + ".json")


def job(k):
    from campaign import Work

    ref = test.job("matched", "Fifth")
    return Work(
        "rule-time-exchange-" + k,
        marker(k),
        (*ref.command[:-3], "rule_time_exchange.py", k),
        (ref.marker, r.marker("Fifth"), r.trial.marker("project", "Fifth")),
    )


def sources():
    short, long = r.test.sources()
    field = '"blk.25.ffn_up.weight"'
    ctor = "Gain gain(model,ctx);"
    if (
        short.count(field) != 1
        or long.count(ctor) != 1
        or long.count("require(argc==2,") != 1
        or long.count("int main(") != 1
    ):
        raise ValueError("Unrecognized native runner")
    short = short.replace(field, '"blk.25.ffn_gate.weight"')
    start = short.index("            amplified[j]=original[j];")
    end = short.index("\n        }\n    }\n    void set(", start)
    short = short[:start] + "            amplified[j]=original[j];" + short[end:]
    long = long.replace("int main(", CPP.read_text() + "\nint main(")
    long = long.replace("require(argc==2,", "require(argc==3,")
    long = long.replace(ctor, ctor + "\n    load_gate(gain,argv[2]);")
    return short, long


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, text in zip((r.test.t.CPP, d.CPP), sources(), strict=True):
        (ROOT / name.name).write_text(text)
    r.test.t.build(ROOT / d.CPP.name, EXE)
    return EXE


def config(k, study):
    marker(k)
    parent, examples = r.trial.config("project", "Fifth")
    edited, other = test.config("matched", "Fifth", study)
    if (
        examples != other
        or {**edited, "model": parent["model"], "method": "project"} != parent
    ):
        raise ValueError("Different examples or deployment settings")
    native = (
        r.trial.checked("project", "Fifth")
        if k == "project"
        else test.checked(k, "Fifth", study)
    )
    files = {"project": parent["model"], "matched": edited["model"]}
    alt = "matched" if k == "project" else "project"
    return (
        {
            **parent,
            "method": k,
            "model": files[k],
            "alternate": files[alt],
            "runner": digest(sources()),
            "native": digest(native),
        },
        examples,
        native,
        alt,
    )


def validate(data, native):
    d.validate(data)
    a, b = data["modes"]["00"], native["modes"]["00"]
    if data["work"] != native["work"] or any(
        a[key] != b[key] for key in ("scores", "lengths")
    ):
        raise ValueError("Ordinary run changed during exchange")


def checked(k, study):
    cfg, _, native, _ = config(k, study)
    doc = read(marker(k))
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed exchange trial")
    validate(doc["data"], native)
    return doc["data"]


def run(k):
    with r.trial.mix.source_snapshot():
        study = fit.checked()
        cfg, examples, native, alt = config(k, study)
        if checksum(FILES[alt]) != cfg["alternate"]:
            raise ValueError("Alternate deployment changed")
        exe = build()
        data = d.execute(
            cfg,
            examples,
            marker(k).with_suffix(".log"),
            path=FILES[k],
            runner=exe,
            extra_paths=(FILES[alt],),
        )
        validate(data, native)
        if (
            checksum(FILES[alt]) != cfg["alternate"]
            or digest(sources()) != cfg["runner"]
        ):
            raise ValueError("Changed counterfactual")
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    print(
        "Verified",
        k,
        {m: len(fit.report.PAIRS(v["scores"])) for m, v in data["modes"].items()},
    )


if __name__ == "__main__":
    run(sys.argv[1])
