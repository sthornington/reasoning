"""Test whether changing a few early work decisions recovers a conditional final answer."""

import subprocess
import sys
import time
from pathlib import Path

import dense_joint_memory as m
from binding_portable import checksum
from skills_probe import digest
from width_study import read

ROOT = m.ROOT / "prefix"
BUILT = ROOT / "built.json"
SCRIPT = Path(__file__)
EXE = ROOT / "lead"
PANELS = (m.WIDE, m.REPEAT)
ARMS = (
    "base",
    "common",
    "one",
    "four",
    "sixteen",
    "first128",
    "other1",
    "other4",
    "other16",
    "other128",
    "reset",
)
BUDGET = dict(zip(ARMS, (0, 128, 1, 4, 16, 128, 1, 4, 16, 128, 0), strict=True))


def source():
    return m.source().split("int main(")[0] + SCRIPT.with_suffix(".inc").read_text()


def config():
    return {
        "program": checksum(SCRIPT),
        "code": digest(source()),
        "parent": m.runtime(),
        "arms": list(ARMS),
        "budget": BUDGET,
    }


def built(file=BUILT):
    result = m.c.load(file, config())
    if (
        result != {"binary": checksum(EXE)}
        or EXE.with_suffix(".cpp").read_text() != source()
    ):
        raise ValueError("Changed runner")
    return result


def build():
    if BUILT.exists():
        return built()
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(source())
    m.p.p.BUILD.build(cpp, EXE)
    if subprocess.check_output([EXE], env=m.p.env(), text=True) != "Policy checked\n":
        raise ValueError("Override test failed")
    m.c.save(BUILT, cfg, {"binary": checksum(EXE)}, built)


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Unknown prompt set")
    return ROOT / (panel + ".json")


def rotate(keys):
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    if len(groups) != 4 or any(len(v) != 6 for v in groups.values()):
        raise ValueError("Different alphabets")
    peer = [None] * 24
    for group in groups.values():
        for i, j in zip(group, group[1:] + group[:1], strict=True):
            peer[i] = j
    if sorted(peer) != list(range(24)) or any(
        i == j or keys[i] != keys[j] for i, j in enumerate(peer)
    ):
        raise ValueError("Unmatched control")
    return peer


def setup(panel):
    marker(panel)
    cfg, ids, targets, _ = m.aligned(panel)
    previous = m.c.load(m.marker(panel), cfg)["rows"]
    games = m.names(panel)[0].suite().dataset()[0][1]
    peer = rotate([k for k, _, _ in games])
    if len(ids) != len(previous) or len(ids) != 24:
        raise ValueError("Different originals")
    return (
        {
            "baseline": cfg,
            "exchange": read(m.marker(panel))["digest"],
            "policy": config(),
            "native": built(),
            "controls": digest(peer),
        },
        ids,
        targets,
        previous,
        peer,
    )


def validate(rows, common, previous, peer):
    if len(rows) != 24 or not 0 <= common <= 128 or len(previous) != 24:
        raise ValueError("Incomplete replay")

    def span(i):
        z = previous[i]["www"]
        return min(128, z[4] - (1 if z[3] == "closed" else 3))

    for i, row in enumerate(rows):
        if set(row) != set(ARMS) or common > span(i):
            raise ValueError("Invalid coverage")
        for mode, v in row.items():
            text, n, done, state, changed, size, first, last = v
            if (
                not isinstance(done, bool)
                or not 1 <= n <= 768
                or state not in ("limit", "early", "closed")
                or (not done and text)
                or size
                != (
                    common
                    if mode == "common"
                    else span(peer[i] if mode.startswith("other") else i)
                )
                or not 0 <= changed <= min(size, BUDGET[mode])
            ):
                raise ValueError("Invalid decision budget")
            if changed == 0:
                if (first, last) != (-1, -1) or v[:4] != previous[i]["ddd"][:4]:
                    raise ValueError("No-op or rollback changed")
            elif (
                not 0 <= first <= last < size or last - first + 1 < changed or last >= n
            ):
                raise ValueError("Touched the wrong position")
        for a, b in (
            ("one", "four"),
            ("four", "sixteen"),
            ("sixteen", "first128"),
            ("other1", "other4"),
            ("other4", "other16"),
            ("other16", "other128"),
        ):
            x, y = row[a], row[b]
            if (
                x[4] != min(y[4], BUDGET[a])
                or x[6] != y[6]
                or x[7] > y[7]
                or (x[4] == y[4] and x != y)
            ):
                raise ValueError("Inconsistent nested interventions")


def decode(text, previous, peer):
    lines = iter(text.splitlines())
    if next(lines) != "READY":
        raise ValueError("No startup")

    def take():
        q, j = m.p.prediction(next(lines))
        return [q.text, q.tokens, q.done, q.state, j]

    for i in (0, 12):
        for name in m.OWN:
            for k in range(i, i + 12):
                if take() != [*previous[k][name][:4], -1]:
                    raise ValueError("Original changed")
    tag, n = next(lines).split()
    if tag != "COMMON":
        raise ValueError("Missing common prefix")
    rows = [{} for _ in range(24)]
    for mode in ARMS:
        for row in rows:
            key, size, first, last = next(lines).split()
            if key != "EDIT":
                raise ValueError("Missing position data")
            row[mode] = [*take(), int(size), int(first), int(last)]
    if list(lines) != ["VERIFIED"]:
        raise ValueError("Missing rollback")
    validate(rows, int(n), previous, peer)
    return rows, int(n)


def checked(panel, file=None):
    cfg, _, targets, previous, peer = setup(panel)
    doc = m.c.load(file or marker(panel), cfg)
    validate(doc["rows"], doc["common"], previous, peer)
    if not 0 < doc["seconds"] < 86400:
        raise ValueError("Bad duration")
    return targets, previous, doc


def run(panel):
    dest = marker(panel)
    if dest.is_file():
        return checked(panel)
    cfg, ids, _, old, peer = setup(panel)
    m.verify(cfg["baseline"])
    files = [v for w in m.j.WIDTHS for v in m.j.files(w, m.j.JOINT)]
    prompts = " ".join(map(str, peer)) + "\n" + m.payload(ids)
    log = dest.with_suffix(".log")
    print("Verified panel and original replies", panel, flush=True)
    started = time.monotonic()
    with log.open("w") as f:
        result = subprocess.run(
            [EXE, *files],
            input=prompts,
            stdout=subprocess.PIPE,
            stderr=f,
            text=True,
            env=m.p.env(),
            check=True,
        )
    secs = time.monotonic() - started
    if log.read_text(errors="replace").count("offloaded 27/27 layers to GPU") != 2:
        raise ValueError("GPU placement")
    rows, n = decode(result.stdout, old, peer)
    m.verify(cfg["baseline"])
    m.c.save(
        dest,
        cfg,
        {"rows": rows, "common": n, "seconds": secs},
        lambda f: checked(panel, f),
    )
    print("Verified prefix tests", panel, n, round(secs, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "memory-prefix-build",
        BUILT,
        ("flock", ".local/action-fit.lock", "python3", "-B", SCRIPT.name, "build"),
        (m.BUILT,),
    )
    for panel in PANELS:
        deps = [BUILT, m.marker(panel)]
        if panel == m.REPEAT:
            deps.append(marker(m.WIDE))
        yield Work(
            "memory-prefix-" + panel,
            marker(panel),
            (*m.c.d.job().command[:-2], SCRIPT.name, panel),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            build()
        else:
            run(sys.argv[1])
