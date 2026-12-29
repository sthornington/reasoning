"""Record unlabeled pre-decision activations for matched evidence displays."""

import subprocess
import sys
from pathlib import Path

import rule_band as b
import rule_joint_year as year
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t = year.trial
ROOT = b.ROOT / "readout"
ARMS = {"cross010": 4, "centered12": 4, "repeat": 0, "chain8": 8}
STRIDE = 8448 + 3072
COUNT = 576


def root(k):
    if k not in ARMS:
        raise ValueError("Unexpected student")
    return ROOT / k


def marker(k):
    return root(k) / "trace.json"


def job(k):
    from campaign import Work

    return Work(
        "rule-card-trace-" + k,
        marker(k),
        (*b.job().command[:-1], "rule_card_trace.py", k),
        (t.bands.DONE, year.marker(k), t.marker(k, "direct")),
    )


def sources():
    return (*b.x.chain.t.sources()[:2], Path("rule_card_trace.cpp").read_text())


def compile_trace(k):
    out = root(k)
    out.mkdir(exist_ok=True, parents=True)
    for name, src in zip(
        ("network_head.h", "network_body.h", "observe.cpp"), sources(), strict=True
    ):
        (out / name).write_text(src)
    b.v.t.build(out / "observe.cpp", out / "observe")


def cases():
    training, held = b.training()
    prompts = [r[:2] for r in training + held]
    season = year.other.season
    g = season.g
    book = season.b.load()
    cat = read(g.h.x.h.SNAPSHOT)
    g.inputs(cat)
    season.inputs(book)
    for key in ("prior", *season.LABELS):
        qs = g.panel() if key == "prior" else season.panel(book, key)
        lookup = {(q["name"], q["above"], q["condition"]): q for q in qs}
        if len(lookup) != 144:
            raise ValueError("Missing evidence conditions")
        for name in (g.book if key == "prior" else book).TOPICS:
            for above in (True, False):
                for state, condition in enumerate(
                    ("measurement", "wrong", "mismatch", "reading")
                ):
                    q = lookup[name, above, condition]
                    if (
                        (name in q["others"]) != (state >= 2)
                        or (q["month"] == q["observation"]) != (state in (0, 3))
                        or q["need"] != ("catalog", "both", "web", "read")[state]
                    ):
                        raise ValueError("Unmatched intervention")
                    prompt = (
                        g.render(q, [], cat)
                        if key == "prior"
                        else g.h.x.render(q, [], book.catalog, book)
                    )
                    prompts.append(tuple(prompt))
    if len(prompts) != COUNT or len(set(prompts)) != COUNT:
        raise ValueError("Duplicate evidence")
    return prompts


def config(k, files):
    return {
        "version": 1,
        "arm": k,
        "model": files[k]["sha256"],
        "drop": ARMS[k],
        "program": digest(sources()),
        "cases": digest(cases()),
        "libraries": b.config()["libs"],
    }


def inventory(k):
    module = t.study(k)
    if module is t.chain:
        doc = read(module.marker(ARMS[k]))
        if digest(doc["data"]) != doc["digest"]:
            raise ValueError("Changed parent")
        return doc["data"]["files"]
    return read(module.DONE)["files"]


def check(k, doc):
    data = doc["data"]
    if (
        doc["config"] != config(k, inventory(k))
        or doc["digest"] != digest(data)
        or len(data["top"]) != COUNT
        or len(data["lengths"]) != COUNT
        or not all(0 <= i < 131072 for i in data["top"])
        or not all(6 <= n <= 512 for n in data["lengths"])
    ):
        raise ValueError("Changed readout")
    return data


def checked(k):
    data = check(k, read(marker(k)))
    file = root(k) / "features.bin"
    if (
        file.stat().st_size != COUNT * (26 - ARMS[k]) * STRIDE * 4
        or checksum(file) != data["trace"]
        or checksum(root(k) / "observe") != data["binary"]
    ):
        raise ValueError("Changed capture")
    return data


def collect(k, prompts, device="gpu", *, output=None):
    exe = root(k) / "observe"
    folder = root(k) if output is None else output
    filename = folder / "features.partial"
    payload = f"{len(prompts)}\n".encode() + b"".join(
        b.v.request(pair) for pair in prompts
    )
    with (folder / "observe.log").open("wb") as log:
        proc = subprocess.run(
            [exe, t.study(k).path(k), str(ARMS[k]), filename, device],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    lines = [list(map(int, line.split())) for line in proc.stdout.decode().splitlines()]
    index, tokens, lengths = zip(*lines, strict=True)
    if (
        list(index) != list(range(len(prompts)))
        or filename.stat().st_size != len(prompts) * (26 - ARMS[k]) * STRIDE * 4
    ):
        raise ValueError("Partial capture")
    return filename, {
        "top": list(tokens),
        "lengths": list(lengths),
        "trace": checksum(filename),
        "binary": checksum(exe),
    }


def run(k):
    files = t.study(k).checked(k)
    cfg = config(k, files)
    compile_trace(k)
    file, data = collect(k, cases())
    if checksum(t.study(k).path(k)) != cfg["model"]:
        raise ValueError("Changed deployment")
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    check(k, doc)
    file.replace(root(k) / "features.bin")
    write(marker(k), doc)
    checked(k)
    print("Verified", k, COUNT, "prompts")


if __name__ == "__main__":
    run(sys.argv[1])
