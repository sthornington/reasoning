"""Separate the work instruction from the duration and content of student work."""

import subprocess
import time

import rule_deliberation as d
import writer_cross as cross
from binding_portable import checksum
from compact_lora_trial import budgets
from inquiry import write
from skills_probe import digest
from width_study import read

t = d.t
ROOT = d.ROOT / "duration"
LENGTHS = (4, 16, 64, 128)
PANELS = ("Confirmation", "Fourth")
LABELS = {"short": "Direct", "empty": "Empty"} | {
    f"{kind}{n}": f"{label} {n}"
    for n in LENGTHS
    for kind, label in (("own", "Own"), ("swap", "Opposite"))
}


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Wrong duration panel")
    return ROOT / (panel + ".json")


def job(panel):
    from campaign import Work

    return Work(
        "rule-duration-" + panel.lower(),
        marker(panel),
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "rule_duration.py",
            panel,
        ),
        (d.marker(panel), t.DONE, t.PANELS[panel].INPUTS),
    )


def config(panel):
    cfg, examples = d.config(panel)
    if cfg != read(d.marker(panel))["config"] or cross.t is not t.m.t:
        raise ValueError("Mismatch with long deployment")
    bench = t.PANELS[panel]
    short = bench.verified(read(bench.INPUTS))[24]
    direct = [short[t.m.r.live.DIRECT, q.prompt] for q in bench.questions()]
    for i, (p, _) in enumerate(examples):
        if (
            p[-1] != 34
            or direct[i][-4:] != [34, *d.reserve.END]
            or direct[i][-27:-3] != p[-24:]
            or len(p) + max(LENGTHS) + 3 + 24 > 384
            or bench.questions()[i].uid[:-1] != bench.questions()[i ^ 1].uid[:-1]
            or examples[i][1] == examples[i ^ 1][1]
        ):
            raise ValueError("Changed pair or template")
    return (
        {
            "long": digest(cfg),
            "short": digest(direct),
            "batch": 12,
            "answer": 24,
            "lengths": list(LENGTHS),
            "model": cfg["model"],
            "rows": cfg["rows"],
            "version": 1,
            "source": checksum(t.CPP),
            "server": checksum(cross.live.BINS / "llama-server"),
        },
        direct,
        examples,
    )


def assemble(direct, examples, work):
    if (
        len(direct) != len(examples)
        or len(work) != len(examples)
        or len(work) % 2
        or any(len(v) > max(LENGTHS) or 2 in v or 35 in v for v in work)
    ):
        raise ValueError("Invalid work group")
    groups = {k: [] for k in LABELS}
    for i, (p, expected) in enumerate(examples):
        groups["short"].append((direct[i], expected))
        groups["empty"].append((p + d.reserve.END, expected))
        for n in LENGTHS:
            size = min(n, len(work[i]), len(work[i ^ 1]))
            for label, index in (("own", i), ("swap", i ^ 1)):
                groups[label + str(n)].append(
                    (p + work[index][:size] + d.reserve.END, expected)
                )
    return groups


def collect(reader, examples):
    pieces = []
    for i in range(0, len(examples), reader.slots):
        batch = [p for p, _ in examples[i : i + reader.slots]]
        raw = reader.complete(batch, max(LENGTHS), cache_prompt=False)
        if len(raw) != len(batch):
            raise ValueError("Missing work")
        for v in raw:
            ids = v["tokens"]
            if (
                v["truncated"]
                or len(ids) != v["tokens_predicted"]
                or not 1 <= len(ids) <= max(LENGTHS)
                or 2 in ids[:-1]
                or v["stop_type"] not in ("limit", "eos")
                or (v["stop_type"] == "eos") != (ids[-1] == 2)
                or ids[-1] != 2
                and len(ids) != max(LENGTHS)
            ):
                raise ValueError("Invalid work draft")
            pieces.append(cross.prefix(ids))
    return pieces


def validate(data):
    t.validate(data, {k: range(144) for k in LABELS})
    if (
        not 0 < data["draft_seconds"] < 1e5
        or len(data["lengths"]) != 144
        or any(
            type(n) is not int or not 0 <= n <= max(LENGTHS) for n in data["lengths"]
        )
        or set(data["draft_buffers"]) != {"KV", "model", "compute"}
        or not all(0 < v < 1e5 for v in data["draft_buffers"].values())
    ):
        raise ValueError("Changed duration data")


def checked(panel):
    doc = read(marker(panel))
    if doc["config"] != config(panel)[0] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Duration inputs changed")
    validate(doc["data"])
    return doc["data"]


def run(panel):
    cfg, direct, examples = config(panel)
    ROOT.mkdir(parents=True, exist_ok=True)
    draft = ROOT / (panel + "-draft.log")
    with cross.server(t.m.BASE, cfg["model"], draft) as (reader, _):
        start = time.monotonic()
        pieces = collect(reader, examples)
        seconds = time.monotonic() - start
    groups = assemble(direct, examples, pieces)
    path = t.m.t.path(t.m.BASE)
    t.build()
    seqs = [v for items in groups.values() for v, _ in items]
    text = " ".join(map(str, cfg["rows"])) + "\n" + str(len(seqs)) + "\n"
    text += "".join(str(len(v)) + " " + " ".join(map(str, v)) + "\n" for v in seqs)
    log = ROOT / (panel + "-responses.log")
    with log.open("wb") as fp:
        proc = subprocess.run(
            [str(t.EXE), str(path)],
            input=text.encode(),
            stdout=subprocess.PIPE,
            stderr=fp,
            check=True,
        )
    data = {
        "modes": t.parse(proc.stdout.decode("ascii"), groups),
        "lengths": list(map(len, pieces)),
        "draft_seconds": seconds,
        "draft_buffers": budgets(
            draft.read_text(errors="replace"), t.m.BASE, adapter=False
        ),
        "buffers": budgets(log.read_text(errors="replace"), t.m.BASE, adapter=False),
    }
    validate(data)
    if checksum(path) != cfg["model"] or config(panel)[0] != cfg:
        raise ValueError("Changed runtime inputs")
    write(marker(panel), {"config": cfg, "data": data, "digest": digest(data)})
    checked(panel)
    print(
        panel,
        [(k, len(t.e.pairs(v))) for k, v in data["modes"]["10"]["scores"].items()],
    )


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
