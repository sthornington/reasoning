"""Collect only training inputs in the native 2.39B runtime and verify unmodified answers."""

import sys
from pathlib import Path

import rule_shield_inputs as lesson
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

f, r = lesson.prior, lesson.r
ROOT = lesson.ROOT
CPP = Path("rule_shield.cpp")
EXE = ROOT / "capture"
TIMES = (1, 8, 32, 96, 192, 384, 512, 704)
TRAIN = r.TRAIN


def marker(panel):
    if panel not in TRAIN:
        raise ValueError("Forbidden data for fitting")
    return ROOT / (panel + ".json")


def states(panel):
    return marker(panel).with_suffix(".bin")


def job(panel):
    from campaign import Work

    base = r.job(panel)
    return Work(
        "rule-shield-capture-" + panel.lower(),
        marker(panel),
        (*base.command[:-2], "rule_shield_capture.py", panel),
        (base.marker, lesson.DONE),
    )


def sources():
    short, long = r.test.sources()

    def change(old, new):
        nonlocal long
        if long.count(old) != 1:
            raise ValueError("Different runner")
        long = long.replace(old, new)

    change("struct Boundary {", CPP.read_text() + "\nstruct Boundary {")
    change("require(argc==2,", "require(argc==4,")
    change(
        "    auto * ctx=llama_init_from_model(model,cp);",
        """    capture.out.open(argv[2],std::ios::binary|std::ios::trunc);
    require(bool(capture.out),"Could not save training inputs");
    cp.cb_eval=observe_input;
    cp.cb_eval_user_data=&capture;
    auto * ctx=llama_init_from_model(model,cp);""",
    )
    change(
        '    require(batch,"Missing batch");',
        """    require(batch,"Missing batch");
    bool controls=std::strcmp(argv[3],"-")!=0;
    if(controls) training(gain,batch,argv[3]);""",
    )
    line = "        auto next=step(gain,batch,int(active.size()),vocab);"
    cond = " || ".join(f"t=={i}" for i in TIMES)
    change(
        line + "\n        // At the cap",
        f"""        bool record={cond};
        if(record) capture.begin(Batch);
{line}
        if(record) capture.check();
        // At the cap""",
    )
    change(
        "    llama_batch_ext_free(batch);",
        f"""    capture.out.close();
    require(bool(capture.out) && capture.batches==(controls?136:0)+count/Batch*{len(TIMES)},"Incomplete capture");
    llama_batch_ext_free(batch);""",
    )
    return short, long


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, text in zip((r.test.t.CPP, r.test.d.CPP), sources(), strict=True):
        (ROOT / name.name).write_text(text)
    r.test.t.build(ROOT / r.test.d.CPP.name, EXE)
    return EXE


def config(panel):
    marker(panel)
    native = r.checked(panel)
    cfg = read(r.marker(panel))["config"]
    if any(state != "limit" for state, _, _ in native["work"]):
        raise ValueError("Need full work groups")
    return {
        "version": 1,
        "panel": panel,
        "runner": digest(sources()),
        "native": digest(native),
        "prompts": cfg["prompts"],
        "rows": cfg["rows"],
        "model": cfg["model"],
        "times": list(TIMES),
        "training": digest(lesson.checked()),
        "controls": 674 if panel == TRAIN[0] else 0,
    }


def validate(cfg, doc, path):
    n = cfg["controls"] + 144 * len(TIMES)
    if (
        doc["rows"] != n
        or path.stat().st_size != n * 3072 * 4
        or doc["states"] != checksum(path)
    ):
        raise ValueError("Invalid training capture")


def checked(panel):
    doc = read(marker(panel))
    cfg = config(panel)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed calibration")
    validate(cfg, doc["data"], states(panel))
    return doc["data"]


def run(panel):
    with r.trial.mix.source_snapshot():
        cfg = config(panel)
        _, group = r.config(panel)
        examples = [(seq, answer) for seq, answer, _ in group]
        prefix = ROOT / "training.txt"
        temp = states(panel).with_suffix(".partial")
        if cfg["controls"]:
            seqs = lesson.checked()
            if sum(n for _, n in seqs) != cfg["controls"]:
                raise ValueError("Incomplete anchors")
            prefix.write_text(
                "".join(" ".join(map(str, (len(x), n, *x))) + "\n" for x, n in seqs)
            )
        try:
            doc = r.test.d.execute(
                cfg,
                examples,
                marker(panel).with_suffix(".log"),
                path=f.PARENT,
                runner=build(),
                extra_paths=(temp, prefix if cfg["controls"] else "-"),
            )
        finally:
            prefix.unlink(missing_ok=True)
        base = read(r.marker(panel))["data"]
        if (
            doc["work"] != base["work"]
            or any(
                doc["modes"]["00"][k] != base["results"]["after"][k]
                for k in ("scores", "lengths")
            )
            or digest(base) != cfg["native"]
        ):
            raise ValueError("Training capture changed work or answers")
        data = {"states": checksum(temp), "rows": cfg["controls"] + 144 * len(TIMES)}
        validate(cfg, data, temp)
    temp.replace(states(panel))
    write(marker(panel), {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified", panel, data["rows"])


if __name__ == "__main__":
    run(sys.argv[1])
