"""Collect self-generated count logits and hidden states on the discovery puzzles."""

import subprocess
from pathlib import Path
from time import monotonic

import dense_alias_trial as parent
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

a = parent.a
r = parent.r
fit = parent.fit
ROOT = a.ROOT / "five"
TRACE = ROOT / "features.bin"
OBSERVED = ROOT / "observed.json"
STRIDE = 8448 + 3072


def prompt(name, claims):
    return (
        f"Assume {name} holds the key. Statements: "
        + " ".join(claims)
        + " How many of these four statements are true? Reply with only one word: zero, one, two, three or four."
    )


def grouped(parts):
    if len(parts) % 4:
        raise ValueError("Incomplete counterfactuals")
    situations = []
    for index in range(0, len(parts), 4):
        u, v, s, t = parts[index : index + 4]
        if (
            u[0] != v[0]
            or (u[0], u[2]) != (s[0], s[2])
            or (v[0], v[2]) != (t[0], t[2])
            or u[1] != v[1]
            or t[1] != s[1]
            or u[1] == s[1]
            or sum(b != c for b, c in zip(u[2], v[2], strict=True)) != 1
        ):
            raise ValueError("Unmatched clue")
        for j in range(4):
            for names, _, claims in (u, v):
                situations.extend((name, claims[j:] + claims[:j]) for name in names)
    return situations


def training():
    cases = grouped([a.parse(q.prompt) for q in a.t.rows(a.t.TRAIN)])
    if len(cases) != 1536:
        raise ValueError("Different discovery split")
    return cases


def design(cases):
    return [a.judge(name, claim) for name, claims in cases for claim in claims]


def compressed(cases):
    return [prompt(name, claims) for name, claims in cases]


def unique(values):
    return list(dict.fromkeys(values))


def unpack(ps, packet):
    ordered = unique(ps)
    if packet["prompts"] != digest(ordered) or not packet["seconds"] > 0:
        raise ValueError("Wrong prompt set")
    lookup = dict(zip(ordered, packet["rows"], strict=True))
    return [lookup[p] for p in ps]


def teacher(cases, engine, bonus):
    ps = design(cases)
    judgments = unpack(ps, engine("judge", unique(ps)))
    labels = [int(s[1] > s[0]) for _, _, s in judgments]
    counts = [r.count_prompt(labels[i : i + 4]) for i in range(0, len(labels), 4)]
    answers = unpack(counts, engine("count", unique(counts)))
    return [[s[2], s[3], s[4] + bonus, s[5], s[6]] for _, _, s in answers]


def config():
    truth = fit.f.records()["files"][fit.BASE]
    return {
        "version": 1,
        "source": checksum(Path(__file__)),
        "probe": a.config(),
        "training": digest(training()),
        "adapter": truth["sha256"],
        "bonus": fit.records()["bonus"],
    }


def capture(ps):
    payload = f"{len(ps)} 1\n".encode() + b"".join(
        a.t.c.b.v.request((a.t.g.DIRECT, s)) for s in ps
    )
    tmp = TRACE.with_suffix(".partial")
    log = ROOT / "capture.log"
    start = monotonic()
    with log.open("wb") as stream:
        raw = subprocess.check_output(
            [a.EXE, a.t.model(a.t.BASE), "none", tmp, "gpu"],
            input=payload,
            stderr=stream,
        )
    elapsed = monotonic() - start
    rows = a.decode(raw, len(ps))
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or tmp.stat().st_size != len(ps) * STRIDE * 4
    ):
        raise ValueError("Missing features or offload")
    tmp.replace(TRACE)
    return {"rows": rows, "seconds": elapsed, "prompts": digest(ps)}


def checked(file=OBSERVED):
    doc = read(file)
    data = doc["data"]
    cfg = config()
    cases = training()
    ps = compressed(cases)
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or len(data["student"]["rows"]) != len(cases)
        or data["student"]["prompts"] != digest(ps)
        or checksum(TRACE) != data["trace"]
        or TRACE.stat().st_size != len(ps) * STRIDE * 4
    ):
        raise ValueError("Changed self-distillation inputs")
    targets = teacher(cases, lambda key, inputs: data[key], cfg["bonus"])
    if digest(targets) != data["targets"]:
        raise ValueError("Changed targets")
    return data, targets


def observe():
    if OBSERVED.exists():
        checked()
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    cases = training()
    if checksum(a.t.model(a.t.BASE)) != cfg["probe"]["model"]:
        raise ValueError("Different student")
    data = {}

    def engine(stage, ps):
        print("Self-teacher", stage, len(ps), flush=True)
        data[stage] = a.run(ps, "five-" + stage, fit.path(fit.BASE))
        return data[stage]

    data["targets"] = digest(teacher(cases, engine, cfg["bonus"]))
    print("Independent count states", len(cases), flush=True)
    data["student"] = capture(compressed(cases))
    data["trace"] = checksum(TRACE)
    if cfg != config() or checksum(a.t.model(a.t.BASE)) != cfg["probe"]["model"]:
        raise ValueError("Changed inputs")
    tmp = OBSERVED.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(OBSERVED)
    print("Verified self-generated logits and states", flush=True)


def job():
    from campaign import Work

    return Work(
        "five-observe",
        OBSERVED,
        (*a.d.job().command[:-2], "dense_five.py"),
        (fit.DONE, fit.f.DONE, a.DONE),
    )


if __name__ == "__main__":
    observe()
