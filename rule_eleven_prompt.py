"""Test whether a prompt segment is needed or sufficient for tool opening at block 11."""

import math
import subprocess
import sys
from pathlib import Path

import rule_eleven_time as t
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

REGIONS = (
    "Start",
    "Instructions",
    "Question",
    "Cards",
    "Measurement",
    "Budget",
    "Response",
)
MODES = ("remove", "retain")
ORDERS = tuple((region, action) for region in REGIONS for action in MODES)


def marker(k):
    return t.folder(k) / "segments.json"


def job(k):
    from campaign import Work

    return Work(
        "rule-eleven-prompt-" + k,
        marker(k),
        (*t.job(k).command[:-2], "rule_eleven_prompt.py", k),
        (t.marker(k),),
    )


def message(system, user):
    lines = user.split("\n")
    if len(lines) != 5 or not all(lines):
        raise ValueError("Changed evidence")
    render = t.b.v.render(system, user)
    pos = render.index("[INST]") + len("[INST]")
    if not render[pos:].startswith(user) or render.count("[INST]") != 1:
        raise ValueError("Changed instructions")
    spans = [
        render[:pos],
        lines[0],
        "\n" + "\n".join(lines[1:3]),
        "\n" + lines[3],
        "\n" + lines[4],
        render[pos + len(user) :],
    ]
    if "".join(spans) != render or not spans[-1].startswith("[/INST]"):
        raise ValueError("Missing segment")
    ends = [len("".join(spans[: i + 1]).encode()) for i in range(len(spans))]
    return (" ".join(map(str, ends)) + "\n" + render).encode()


def sources():
    return (*t.sources()[:2], Path("rule_eleven_prompt.cpp").read_text())


def config(k):
    payload = b"".join(message(s, u) for s, u, _ in t.cases())
    return {
        "version": 1,
        "timing": digest(read(t.marker(k))),
        "regions": list(REGIONS),
        "code": digest(sources()),
        "messages": digest(payload.decode()),
    }, payload


def parse(text):
    lines = iter(text.splitlines())
    data = {
        "edges": [],
        "base": [],
        "all": [],
        **{r: {a: [] for a in MODES} for r in REGIONS},
    }

    def row():
        token, *v = next(lines, "").split()
        return [int(token), *map(float, v)]

    for i in range(t.COUNT):
        data["edges"].append([0, 2, *map(int, next(lines, "").split())])
        for field in ("base", "all"):
            data[field].append(row())
        for r, a in ORDERS:
            data[r][a].append(row())
    if next(lines, None) != "RESTORED" or next(lines, None) is not None:
        raise ValueError("Missing segment rollback")
    return data


def validate(data, reference):
    if (
        set(data) != {"edges", "base", "all", *REGIONS}
        or len(data["edges"]) != t.COUNT
        or any(
            len(q) != 8 or q[:2] != [0, 2] or q[-1] > 512 or q != sorted(set(q))
            for q in data["edges"]
        )
        or data["base"] != reference["base"]
        or data["all"] != reference["feed"]["all"]
    ):
        raise ValueError("Different span or reference logits")
    for r in REGIONS:
        if set(data[r]) != set(MODES):
            raise ValueError("Missing control")
        for rows in data[r].values():
            if len(rows) != t.COUNT or any(
                len(v) != 5
                or type(v[0]) is not int
                or not 0 <= v[0] < 131072
                or not all(math.isfinite(z) for z in v)
                for v in rows
            ):
                raise ValueError("Invalid segment scores")


def checked(k):
    doc = read(marker(k))
    if doc["config"] != config(k)[0] or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed spans")
    validate(doc["data"], t.checked(k))
    return doc["data"]


def run(k):
    cfg, payload = config(k)
    ref = t.checked(k)
    path = t.e.cube.path(k)
    source = t.e.config()["sources"][k]["sha256"]
    if checksum(path) != source:
        raise ValueError("Changed model")
    out = t.folder(k) / "segments"
    out.mkdir(exist_ok=True)
    for name, src in zip(
        ("network_head.h", "network_body.h", "region.cpp"), sources(), strict=True
    ):
        (out / name).write_text(src)
    exe = out / "region"
    t.b.v.t.build(out / "region.cpp", exe)
    with (out / "run.log").open("wb") as log:
        res = subprocess.run(
            [exe, path, str(len(t.e.cube.CELLS[k]))],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    data = parse(res.stdout.decode())
    validate(data, ref)
    if checksum(path) != source or cfg != config(k)[0]:
        raise ValueError("Changed model or cases")
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    checked(k)
    print("Verified", k, len(REGIONS), "segments")


if __name__ == "__main__":
    run(sys.argv[1])
