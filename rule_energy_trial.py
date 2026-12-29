"""Gate the clue adapter by the activation range and check token equality per reply."""

import subprocess
import time

import rule_energy as fit
import rule_stream_guard as g
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = fit.ROOT
DONE = ROOT / "short.json"
EXE = ROOT / "test"
ARMS = ("base", "adapter", "conditional")


def job():
    from campaign import Work

    return Work(
        "rule-energy-short",
        DONE,
        (*g.job().command[:-1], "rule_energy_trial.py"),
        (fit.DONE, g.DONE),
    )


def sources(bounds):
    short, long, text = g.sources()

    def swap(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Unexpected decoder")
        text = text.replace(old, new)

    swap(
        "    int remaining=0;",
        "    std::array<double,Batch> strength{};\n    int remaining=0;",
    )
    swap("Scores project(int n) const", "Scores project(int n,double & energy) const")
    swap(
        "        Scores dst{};",
        """        energy=0;
        for(int j=0;j<12;++j) {
            double avg=0;
            for(const auto & z:a) avg+=z[j]/n;
            for(const auto & z:a) energy+=(z[j]-avg)*(z[j]-avg);
        }
        require(std::isfinite(energy),"Nonfinite value energy");
        Scores dst{};""",
    )
    swap("scores[i]=project(n);", "scores[i]=project(n,strength[i]);")
    swap(
        """        auto minus=stream.apply(empty,-20);
        sample("adapter",nullptr,&plus,2);
        sample("reverse",nullptr,&minus,2);""",
        f"""        auto all=sample("adapter",nullptr,&plus,2);
        auto selected=empty;
        std::array<bool,Batch> allow;
        std::cout<<"ACTIVE";
        for(int i=0;i<Batch;++i) {{
            double x=stream.strength[i];
            allow[i]=x>={bounds[0]!r} && x<={bounds[1]!r};
            std::cout<<' '<<int(allow[i]);
            if(allow[i]) for(int j:gain.ids) selected.up[i*Channels+j]=plus.up[i*Channels+j];
        }}
        std::cout<<'\\n';
        auto out=sample("conditional",nullptr,&selected,2);
        for(int i=0;i<Batch;++i)
            require(out[i]==(allow[i]?all:fast)[i],"Conditional tokens disagree");""",
    )
    return short, long, text


def build(bounds):
    ROOT.mkdir(parents=True, exist_ok=True)
    for f, src in zip(
        ("timed_rows.cpp", "timed_deliberation.cpp", "short.cpp"),
        sources(bounds),
        strict=True,
    ):
        (ROOT / f).write_text(src)
    g.r.test.t.build(ROOT / "short.cpp", EXE)


def config():
    bounds = fit.checked()
    cfg, examples, _ = g.config()
    doc = read(g.DONE)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed baseline")
    return {
        **cfg,
        "source": digest(sources(bounds)),
        "bounds": list(bounds),
        "original": digest(doc),
    }, examples


def parse(text, examples):
    normal = []
    switches = []
    for line in text.splitlines():
        if line.startswith("ACTIVE "):
            bits = line.split()[1:]
            if len(bits) != g.BATCH or set(bits) - {"0", "1"}:
                raise ValueError("Bad switches")
            switches.extend(map(int, bits))
        else:
            normal.append(line)
    if len(switches) != len(examples):
        raise ValueError("Missing decisions")
    data = g.parse("\n".join(normal), examples, ARMS)
    flags = {}
    for (_, label, _), bit in zip(examples, switches, strict=True):
        flags.setdefault(label, []).append(bit)
    data["chosen"] = flags
    return data


def validate(data):
    ref = read(g.DONE)["data"]
    scores = data["scores"]
    if set(scores) != set(ARMS) or any(ref["scores"][k] != scores[k] for k in ARMS[:2]):
        raise ValueError("Changed baselines")
    flags = data["chosen"]
    if set(flags) != set(scores["base"]) or set(flags) != set(scores["conditional"]):
        raise ValueError("Missing tasks")
    for label, bits in flags.items():
        yes, no = scores["adapter"][label], scores["base"][label]
        if set(bits) - {0, 1} or scores["conditional"][label] != [
            a if bit else b for a, b, bit in zip(yes, no, bits, strict=True)
        ]:
            raise ValueError("Bad conditional outcome")


def checked():
    doc = read(DONE)
    if doc["digest"] != digest(doc["data"]) or doc["config"] != config()[0]:
        raise ValueError("Changed conditional results")
    validate(doc["data"])
    return doc["data"]


def run():
    with g.r.trial.mix.source_snapshot():
        cfg, examples = config()
        path = g.r.model.path("project")
        if checksum(path) != cfg["model"]:
            raise ValueError("Changed deployment")
        build(cfg["bounds"])
        with DONE.with_suffix(".log").open("wb") as fp:
            start = time.monotonic()
            proc = subprocess.run(
                [str(EXE), str(path), "/dev/null", str(fit.p.PATH), "/dev/null"],
                input=g.r.payload(cfg, examples),
                stdout=subprocess.PIPE,
                stderr=fp,
                check=True,
            )
            elapsed = time.monotonic() - start
        data = parse(proc.stdout.decode("ascii"), examples)
        data["seconds"] = elapsed
        validate(data)
        if checksum(path) != cfg["model"] or cfg != config()[0]:
            raise ValueError("Changed live checks")
        write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
        print("Verified", {k: sum(v) for k, v in checked()["chosen"].items()})


if __name__ == "__main__":
    run()
