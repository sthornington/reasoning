"""Causal exchange of the last attention or feed-forward addition at frozen sites."""

import os
import subprocess
from pathlib import Path
from time import monotonic

import rule_vote_depth as d
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

tr, f, v = d.tr, d.f, d.v
gpu = tr.gpu
ROOT = d.ROOT / "exchanges"
HEADER = Path("rule_vote_swap.h")
SOURCE = ROOT / "swap.cpp"
EXE = ROOT / "swap"
TRACE = ROOT / "results.bin"
DONE = ROOT / "summary.json"
SPANS = {99: "22–23", 95: "20–21", 77: "11–12"}


def source():
    text = gpu.source()
    for old, new in [
        (
            "struct Capture {",
            HEADER.read_text() + "\nstruct Capture {\n    Exchange exchange;",
        ),
        (
            '    if (ask) return std::strcmp(t->name, "result_norm") == 0;',
            """
    auto &swap = static_cast<Capture *>(data)->exchange;
    if (swap.site>0 && swap.name==t->name) {
        if(!ask) swap.apply(t);
        return true;
    }
    if (ask) return !std::strcmp(t->name, "result_norm");
    check(swap.seen==(swap.site>0),"Missing site");
""",
        ),
        ("argc == 5", "argc == 6"),
        (
            "    Capture state;",
            """    Capture state;
    state.exchange.states.open(argv[5],std::ios::binary);
    check(bool(state.exchange.states),"No residuals");""",
        ),
        ("count <= 1024", "count <= 3072"),
        ("state.count = 0;", "state.count = 0; state.exchange.begin();"),
    ]:
        if text.count(old) != 1:
            raise ValueError("Recheck GPU exchange probe")
        text = text.replace(old, new)
    return text


def sites(selection):
    single = list(dict.fromkeys(k for _, *items in selection for k in items))
    return single + list(SPANS)


def order(selection):
    negative = [i for i in range(432) if i % 3 != 0]
    for i in negative:
        yield i, i, -1
    for site in sites(selection):
        for i in (1, 2, 13, 14, 217, 218, 229, 230):
            yield i, i, site
        for i in negative:
            yield i, i + (1 if i % 3 == 1 else -1), site
    for i in negative:
        yield i, i, -1


def jobs():
    import campaign
    import rule_anchor_trial as t

    command = t.job(gpu.edit.PARENT, "direct").command[:-3]
    yield campaign.Work(
        "vote-depth-trace",
        tr.DONE,
        (*command, "rule_vote_trace.py"),
        (gpu.marker("restore"),),
    )
    yield campaign.Work(
        "vote-depth-select", d.DONE, ("python3", "-u", "rule_vote_depth.py"), (tr.DONE,)
    )
    yield job()


def job():
    import campaign
    import rule_anchor_trial as t

    return campaign.Work(
        "vote-exchange-site",
        DONE,
        (*t.job(gpu.edit.PARENT, "direct").command[:-3], "rule_vote_swap.py"),
        (d.DONE, gpu.marker("restore")),
    )


def cfg():
    if SOURCE.read_text() != source():
        raise ValueError("Changed intervention")
    return {
        "version": 1,
        "selection": read(d.DONE)["digest"],
        "source": checksum(SOURCE),
        "executable": checksum(EXE),
        "parent": gpu.config("parent"),
    }


def replay(path, selection):
    base = gpu.trace("parent").read_bytes()[-432 * f.CAPTURE.size :]
    groups = {}
    n = 0
    with path.open("rb") as h:
        for a, b, site in order(selection):
            values = h.read(f.CAPTURE.size)
            if a == b:
                if values != base[a * f.CAPTURE.size : (a + 1) * f.CAPTURE.size]:
                    raise ValueError("Failed original, identity or rollback check")
                n += 1
            else:
                if {a % 3, b % 3} != {1, 2} or a // 3 != b // 3:
                    raise ValueError("Different evidence")
                out = groups.setdefault(str(site), {})
                if str(a) in out:
                    raise ValueError("Duplicate treatment")
                scores = f.CAPTURE.unpack(values)[-4:]
                f.winner(scores)
                out[str(a)] = list(scores)
        if h.read(1):
            raise ValueError("Extra response")
    if len(groups) != len(sites(selection)) or any(
        len(v) != 288 for v in groups.values()
    ):
        raise ValueError("Incomplete intervention")
    return {"scores": groups, "replays": n, "trace": checksum(path)}


def checked(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if (
        doc["config"] != cfg()
        or digest(data) != doc["digest"]
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Invalid swap")
    result = replay(TRACE, read(d.DONE)["data"]["selection"])
    if any(value != data[key] for key, value in result.items()):
        raise ValueError("Changed swaps")
    return data


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    SOURCE.write_text(source())
    v.runner.BUILD.build(SOURCE, EXE)


def run():
    gpu.checked("restore")
    data, _ = d.checked()
    build()
    config = cfg()
    if config["parent"]["identity"] != f.identity():
        raise ValueError("Invalid weights")
    inputs = tr.cross.inputs()
    schedule = list(order(data["selection"]))
    lines = [str(len(schedule))]
    for i, j, site in schedule:
        x = inputs[i][2]
        lines.append(" ".join(map(str, [len(x), *x, i, j, site])))
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    log = ROOT / "swap.log"
    tmp = TRACE.with_suffix(".partial")
    start = monotonic()
    with log.open("wb") as err:
        subprocess.run(
            [
                str(EXE),
                str(v.BASE),
                str(v.ADAPTER),
                str(tmp),
                str(v.THREADS),
                str(tr.TRACE),
            ],
            text=True,
            input="\n".join(lines) + "\n",
            env=env,
            stderr=err,
            check=True,
        )
    elapsed = monotonic() - start
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or cfg() != config
        or config["parent"]["identity"] != f.identity()
        or d.checked()[0] != data
    ):
        raise ValueError("Runtime changed")
    rec = {**replay(tmp, data["selection"]), "seconds": elapsed}
    tmp.replace(TRACE)
    sample = DONE.with_suffix(".pending")
    write(sample, {"config": config, "data": rec, "digest": digest(rec)})
    checked(sample)
    sample.replace(DONE)
    print(
        "Verified", len(schedule), "evaluations including", rec["replays"], "controls"
    )


if __name__ == "__main__":
    run()
