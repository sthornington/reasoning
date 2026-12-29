"""Extract features from each already quantized student during sequential distillation."""

import subprocess

import rule_keep14 as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

j = p.j
fit = p.fit
ROOT = p.ROOT / "chain"
EXE = ROOT / "sample"
TRACE = ROOT / "intact.bin"
DONE = ROOT / "features.json"
STRIDE = fit.WIDTH + 3072


def job():
    from campaign import Work

    return Work(
        "rule-chain-states",
        DONE,
        (*j.job().command[:-1], "rule_chain_states.py"),
        (p.DONE,),
    )


def sources():
    head, body, cpp = j.wide.sources()

    def change(src, edits):
        for before, after in edits.items():
            if src.count(before) != 1:
                raise ValueError("Unexpected tracing program")
            src = src.replace(before, after)
        return src

    body = change(
        body,
        {
            "bool parent, bool cpu": "int drop, bool cpu",
            'tap.name=parent ? "l_out-15" : "l_out-5";': "",
            "(parent ? 3244981248ULL : 1623297024ULL)": "(3244981248ULL-drop*109320192ULL)",
            "(parent ? 26 : 16)": "(26-drop)",
        },
    )
    cpp = change(
        cpp,
        {
            "constexpr int Sites=20, Width=8448;": "static int Start=5,Sites=20; constexpr int Width=8448;",
            "std::array<Floats,Sites>": "std::array<Floats,20>",
            "std::to_string(5+site)": "std::to_string(Start+site)",
            "m>=0 && m<=length": "m>0 && m<=length",
            "argc==4": "argc==6",
            'Network net(argv[1],true,!std::strcmp(argv[3],"cpu"));': """int drop=std::stoi(argv[4]);
        Start=std::stoi(argv[5]);
        Sites=drop ? 1 : 20;
        require(drop>=0 && drop<=8 && Start>=5 && Start+Sites<=25-drop,"Invalid trace site");
        Network net(argv[1],drop,!std::strcmp(argv[3],"cpu"));""",
        },
    )
    return head, body, cpp


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, src in zip(
        ("network_head.h", "network_body.h", "features.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(src)
    j.g.t.r.test.t.build(ROOT / "features.cpp", EXE)


def config():
    old, rows = j.g.t.config()
    keep = [r for r in rows if r[1] == "fit"]
    counts = [len(r[3]) for r in keep]
    if len(counts) != 44 or sum(counts) != 1023 or old != read(j.g.t.DONE)["config"]:
        raise ValueError("Wrong fitting split")
    return {
        "version": 1,
        "source": read(p.SCORES)["config"]["source"],
        "features": digest(sources()),
        "calibration": digest(keep),
        "libs": old["libs"],
        "counts": counts,
    }, keep


def capture(path, rows, output, drop=0, start=5, device="gpu"):
    temp = output.with_suffix(".partial")
    with output.with_suffix(".log").open("wb") as log:
        proc = subprocess.run(
            [str(EXE), str(path), str(temp), device, str(drop), str(start)],
            input=j.g.payload(rows),
            stderr=log,
            stdout=subprocess.PIPE,
            check=True,
        )
    counts = [len(r[3]) for r in rows]
    if proc.stdout.decode() != "".join(
        f"FIT {n}\n" for n in counts
    ) or temp.stat().st_size != sum(counts) * 4 * STRIDE * (1 if drop else 20):
        raise ValueError("Incomplete capture")
    temp.replace(output)


def checked():
    cfg, rows = config()
    doc = read(DONE)
    if (
        cfg != doc["config"]
        or checksum(TRACE) != doc["trace"]
        or checksum(EXE) != doc["binary"]
    ):
        raise ValueError("Changed intact activation capture")
    return rows


def run():
    cfg, rows = config()
    parent = j.config()[2]
    if checksum(parent) != cfg["source"]:
        raise ValueError("Wrong parent")
    build()
    capture(parent, rows, TRACE)
    if checksum(parent) != cfg["source"] or cfg != config()[0]:
        raise ValueError("Changed source")
    write(DONE, {"config": cfg, "trace": checksum(TRACE), "binary": checksum(EXE)})
    checked()
    print("Verified", len(rows), sum(cfg["counts"]))


if __name__ == "__main__":
    run()
