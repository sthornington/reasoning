"""Capture the continuation positions missed by an opening-only training objective."""

import subprocess
from pathlib import Path

import rule_card_follow as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

g = f.grid.grid
trace = f.trace
ROOT = g.folder("repeat") / "suffix"
DONE = ROOT / "capture.json"
FEATURES = ROOT / "positions.bin"


def job():
    from campaign import Work

    return Work(
        "rule-card-prefix",
        DONE,
        (*trace.job("repeat").command[:-2], "rule_card_prefix.py"),
        (f.grid.manifest("repeat"),),
    )


def targets():
    import card_order_fit as cards

    lessons = cards.lessons()[:12]
    labels = []
    for ask, shown, goal, style, slot, seen, _ in g.design():
        commands = lessons[2 * ask + goal][3]
        action = 0 if ask != shown else 1 if ask != seen else 2
        labels.append((commands[action], (goal + style // 2 + slot) % 2))
    return labels


def sources():
    return (*trace.sources()[:2], Path("rule_card_suffix.cpp").read_text())


def config():
    return {
        "version": 1,
        "source": digest(sources()),
        "input": digest(read(g.capture("repeat"))),
        "model": g.config("repeat")["model"],
        "targets": digest(targets()),
        "libs": trace.b.config()["libs"],
    }


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, body in zip(
        ("network_head.h", "network_body.h", "capture.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(body)
    trace.b.v.t.build(ROOT / "capture.cpp", ROOT / "capture")


def validate(data):
    base = read(g.capture("repeat"))["data"]
    tokens = {"FACT": 19267, "WEB": 1488, "YES": 57445, "NO": 14089}
    if len(data["rows"]) != g.N or checksum(ROOT / "capture") != data["program"]:
        raise ValueError("Missing examples")
    for i, (v, (cmd, _)) in enumerate(zip(data["rows"], targets(), strict=True)):
        if (
            len(v) != 4
            or v[:2] != [i, base["lengths"][i]]
            or not 1 <= v[2] < 24
            or v[3] != tokens[cmd.split()[0]]
        ):
            raise ValueError("Changed prefix")


def checked():
    doc = read(DONE)
    data = doc["data"]
    if (
        config() != doc["config"]
        or digest(data) != doc["digest"]
        or checksum(FEATURES) != data["trace"]
        or FEATURES.stat().st_size != 8448 * 4 * sum(v[2] + 1 for v in data["rows"])
    ):
        raise ValueError("Invalid continuation capture")
    validate(data)
    return data


def run():
    cfg = config()
    model = trace.t.study("repeat").path("repeat")
    build()
    temp = FEATURES.with_suffix(".partial")
    if checksum(model) != cfg["model"]:
        raise ValueError("Wrong file")
    packets = [f"{g.N}\n".encode()]
    for example, (action, _) in zip(g.cases(), targets(), strict=True):
        raw = action.encode()
        packets.extend([trace.b.v.request(example), f"{len(raw)}\n".encode(), raw])
    with (ROOT / "capture.log").open("wb") as log:
        proc = subprocess.run(
            [ROOT / "capture", model, temp],
            input=b"".join(packets),
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    if checksum(model) != cfg["model"] or config() != cfg:
        raise ValueError("Changed source")
    rows = [list(map(int, line.split())) for line in proc.stdout.decode().splitlines()]
    data = {
        "rows": rows,
        "trace": checksum(temp),
        "program": checksum(ROOT / "capture"),
    }
    validate(data)
    temp.replace(FEATURES)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print(
        "Verified", len(rows), "openings and", sum(v[2] for v in rows), "later tokens"
    )


if __name__ == "__main__":
    run()
