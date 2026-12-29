"""Test the same live clue intervention on every immediate prompt, without routing."""

import math
import subprocess
import time

import rule_stream as s
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r = s.r
ROOT = s.root / "short"
DONE = ROOT / "score.json"
EXE = ROOT / "test"
ARMS = ("base", "adapter", "reverse")
BATCH = 12


def job():
    from campaign import Work

    return Work(
        "rule-stream-short",
        DONE,
        (*s.job("Fifth").command[:-2], "rule_stream_guard.py"),
        (s.marker("Fifth"), r.trial.marker("project", "logic")),
    )


def sources():
    short, long, driver = s.sources()
    if long.count("Batch=24") != 1:
        raise ValueError("Unexpected batch")
    long = long.replace("Batch=24", "Batch=12")
    driver = driver.replace("length+Total<=Span", "length+27<=384").replace(
        "cp.n_batch=Batch*(Span-Total);", "cp.n_batch=Batch*384;"
    )
    start = driver.index("        auto fast=sample(")
    end = driver.index('        std::cout<<"RESTORED', start)
    driver = (
        driver[:start]
        + """        auto fast=sample("base",&empty,nullptr,0);
        auto plus=stream.apply(empty,20);
        auto minus=stream.apply(empty,-20);
        sample("adapter",nullptr,&plus,2);
        sample("reverse",nullptr,&minus,2);
        require(fast==answer(gain,batch,size,info,0),"Rollback changed reply");
        gain.verify();
"""
        + driver[end:]
    )
    if driver.count("        auto open=Clock::now();") != 1:
        raise ValueError("Unknown time boundary")
    return short, long, driver.replace("        auto open=Clock::now();", "")


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for f, source in zip(
        ("timed_rows.cpp", "timed_deliberation.cpp", "short.cpp"),
        sources(),
        strict=True,
    ):
        (ROOT / f).write_text(source)
    r.test.t.build(ROOT / "short.cpp", EXE)


def config():
    cfg, groups = r.trial.config("project", "logic")
    source = read(r.trial.marker("project", "logic"))
    baseline = r.trial.verify(
        "project", "logic", cfg, groups, r.trial.marker("project", "logic")
    )
    before = s.pack.config()
    examples = []
    for label, v in groups.items():
        if len(v) % BATCH:
            raise ValueError("Require complete groups")
        for seq, gold in v:
            if seq[-4:] != [34, 35, 6566, 1058] or len(seq) > 360:
                raise ValueError("Changed answer boundary")
            examples.append((seq[:-3], label, gold))
    if (
        cfg["model"] != before["model"]
        or len(examples) != 1020
        or cfg["rows"] != before["rows"]
    ):
        raise ValueError("Changed reference")
    return (
        {
            "version": 1,
            "model": cfg["model"],
            "rows": cfg["rows"],
            "near": r.b.g.nearby(cfg["rows"]),
            "source": digest(sources()),
            "adapter": s.pack.checked()["sha256"],
            "baseline": digest(source),
            "inputs": digest(examples),
        },
        examples,
        baseline["modes"]["00"]["scores"],
    )


def parse(text, examples, arms=ARMS):
    lines = iter(text.splitlines())
    out = {k: {} for k in arms}
    elapsed = 0.0
    for i in range(0, len(examples), BATCH):
        label, seconds = next(lines).split()
        if label != "READ" or not 0 < float(seconds) < math.inf:
            raise ValueError("Wrong step")
        elapsed += float(seconds)
        for k in arms:
            if next(lines) != k:
                raise ValueError("Wrong comparison")
            for _, kind, gold in examples[i : i + BATCH]:
                n, first, done, raw = next(lines).split()
                if (
                    not 0 < int(n) <= 24
                    or done not in ("0", "1")
                    or not 0 <= int(first) < 131072
                    or (done == "0" and (int(n) != 24 or raw != "-"))
                    or (int(first) == 2) != (done == "1" and int(n) == 1)
                ):
                    raise ValueError("Bad reply")
                answer = (
                    "" if raw == "-" else bytes.fromhex(raw).decode(errors="replace")
                )
                if kind in ("Verdict", "Requests", "Other"):
                    score = (
                        "timeout"
                        if done == "0"
                        else "correct"
                        if answer.strip() == gold
                        else "wrong"
                    )
                else:
                    score = r.test.t.e.classify(answer, done == "1", gold)
                out[k].setdefault(kind, []).append(score)
        if next(lines) != "RESTORED":
            raise ValueError("Missing rollback")
    if next(lines, None) is not None:
        raise ValueError("Unexpected trailing outputs")
    return {"scores": out, "read": elapsed}


def validate(data, reference, arms=ARMS):
    if (
        set(data["scores"]) != set(arms)
        or not 0 < data["read"] <= data["seconds"] < math.inf
        or set(data["buffers"]) != {"model", "compute", "KV"}
        or not all(0 < x < math.inf for x in data["buffers"].values())
    ):
        raise ValueError("Incomplete runtime data")
    for doc in data["scores"].values():
        if set(doc) != set(reference) or any(
            len(doc[k]) != len(v) or set(doc[k]) - set(r.test.t.e.KINDS)
            for k, v in reference.items()
        ):
            raise ValueError("Inconsistent short scores")


def checked():
    cfg, _, baseline = config()
    doc = read(DONE)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed responses")
    validate(doc["data"], baseline)
    return doc["data"], baseline


def run():
    with r.trial.mix.source_snapshot():
        cfg, examples, baseline = config()
        path = r.model.path("project")
        if checksum(path) != cfg["model"]:
            raise ValueError("Changed base")
        build()
        log = DONE.with_suffix(".log")
        with log.open("wb") as fp:
            start = time.monotonic()
            p = subprocess.run(
                [str(EXE), str(path), "/dev/null", str(s.pack.PATH), "/dev/null"],
                input=r.payload(cfg, examples),
                stdout=subprocess.PIPE,
                stderr=fp,
                check=True,
            )
            elapsed = time.monotonic() - start
        data = parse(p.stdout.decode("ascii"), examples)
        data.update(
            seconds=elapsed,
            buffers=r.test.d.budgets(
                log.read_text(errors="replace"), r.test.d.t.m.BASE, adapter=False
            ),
        )
        validate(data, baseline)
        if checksum(path) != cfg["model"] or cfg != config()[0]:
            raise ValueError("Changed deployment")
        write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
        print(
            "Verified",
            {
                k: sum(s.count("correct") for s in v.values())
                for k, v in checked()[0]["scores"].items()
            },
        )


if __name__ == "__main__":
    run()
