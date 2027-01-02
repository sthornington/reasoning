"""Test the selected channels with same-answer and opposite-answer interventions."""

import math
import random
import struct
import subprocess
import sys
from array import array
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import mean

import dense_reasoning_choice as m
import rule_timed
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
b, r, probe = m.b, m.r, m.c.t.probe
ROOT = m.ROOT / "causal"
PANELS = (r.VERIFY, r.REPEAT)
BASE = probe.BASE
SEED = 412701
ROWS = probe.ROWS
WIDTH = r.WIDTH


def variants(rank):
    if rank not in m.RANKS:
        raise ValueError("Unknown channel selection")
    return (BASE, *(rank + "-" + k for k in m.TREATMENTS))


def root(rank):
    variants(rank)
    return ROOT / rank


def marker(rank):
    return root(rank) / "verified.json"


def source():
    raw = probe.CPP.read_text()
    i = raw.index("    file.seekg(")
    j = raw.index("    verify(file.peek()")
    code = (
        raw[:i]
        + """    std::vector<Input> donors(2*Rows);
    for (auto &v:donors) {
        verify(bool(file.read(reinterpret_cast<char *>(v.data()),sizeof(Input))),"Missing donor");
        for (float x:v) verify(std::isfinite(x),"Bad donor");
    }
"""
        + raw[j:]
    )
    if code.count("donors[row^j]") != 1:
        raise ValueError("Changed donor loop")
    return code.replace("donors[row^j]", "donors[2*row+j]").replace("BF16", "GGUF")


@cache
def config(rank):
    models = {}
    for name in variants(rank):
        unit = m.e if name == BASE else m.runtime()
        trials = [unit.checked(name, panel)["model"] for panel in m.e.test.PANELS]
        if len(set(trials)) != 1:
            raise ValueError("Mismatch between model versions")
        models[name] = trials[0]
    return {
        "rank": rank,
        "script": checksum(SCRIPT),
        "base": probe.checked(),
        "fit": read(m.DONE)["digest"],
        "models": models,
        "seed": SEED,
    }


def donors(keys):
    """Cycle through different pairs of the same skill, panel and teacher answer."""
    by = defaultdict(list)
    for i, key in enumerate(keys):
        by[key].append(i)
    peer = [None] * len(keys)
    for group in by.values():
        for i, j in zip(group, group[1:] + group[:1], strict=True):
            if i // 2 == j // 2:
                raise ValueError("No distinct same-answer donor")
            peer[i] = j
    return peer


def replace(x, opposite, same, ids):
    """Keep the opposite edit exact. Match its length in the control."""
    a, z = array("f", x), array("f", x)
    size = sum((opposite[i] - x[i]) ** 2 for i in ids)
    other = sum((same[i] - x[i]) ** 2 for i in ids)
    if min(size, other) <= 0:
        raise ValueError("Empty intervention")
    ratio = math.sqrt(size / other)
    for i in ids:
        a[i] = opposite[i]
        z[i] += ratio * (same[i] - x[i])
    if not math.isclose(sum((z[i] - x[i]) ** 2 for i in ids), size, rel_tol=1e-5):
        raise ValueError("Unmatched control")
    return a, z


def inputs():
    raw = probe.file(BASE).read_bytes()
    if len(raw) != 4 * ROWS * probe.COUNT:
        raise ValueError("Altered reference")
    return [
        array("f", raw[offset : offset + WIDTH * 4])
        for offset in range(0, len(raw), probe.COUNT * 4)
    ]


def prepare(rank, rows):
    keys = [
        (panel, k, answer)
        for panel in PANELS
        for k, pair in r.pairs(panel)
        for _, answer in pair
    ]
    peer = donors(keys)
    channels = m.checked()["ids"][rank]
    x = inputs()
    path = root(rank) / "donors.bin"
    with path.open("wb") as out:
        for i, j in enumerate(peer):
            if rows[i][1] != rows[j][1] or rows[i][1] != rows[i ^ 1][2]:
                raise ValueError("Wrong probe target")
            for v in replace(x[i], x[i ^ 1], x[j], channels):
                out.write(v.tobytes())
    return path


def summarize(records):
    if len(records) != 48:
        raise ValueError("Expected 24 paired probes")
    scores = [[v[2] for v in cond] for cond in zip(*records, strict=True)]
    right = [[v[1] for v in cond] for cond in zip(*records, strict=True)]
    gaps = [a - b for a, b in zip(scores[1], scores[2], strict=True)]
    paired = [(a + b) / 2 for a, b in zip(gaps[::2], gaps[1::2], strict=True)]
    rng = random.Random(SEED)
    # Four pairs for each of six skills, sampled within skill.
    samples = sorted(
        sum(sum(rng.choices(paired[i : i + 4], k=4)) for i in range(0, 24, 4)) / 24
        for _ in range(1000)
    )
    return [
        *map(mean, scores),
        mean(paired),
        samples[24],
        samples[974],
        sum(v > 0 for v in paired),
        *(sum(a * b for a, b in zip(h[::2], h[1::2], strict=True)) for h in right),
    ]


def statistics(path):
    raw = path.read_bytes()
    if len(raw) != 4 * probe.COUNT * ROWS:
        raise ValueError("Truncated probe")
    records = []
    for k, (x, (_, answer, _)) in enumerate(
        zip(inputs(), probe.ids.checked(), strict=True)
    ):
        start = 4 * k * probe.COUNT
        if x.tobytes() != raw[start : start + 4 * WIDTH]:
            raise ValueError("Upstream values changed")
        items = []
        for j in range(3):
            offset = start + 4 * (WIDTH + (j + 1) * (probe.DIM + 4) - 4)
            idx, ok, gap, margin = struct.unpack_from("<4f", raw, offset)
            if (
                ok != float(idx == answer)
                or not all(map(math.isfinite, (idx, gap, margin)))
                or idx != int(idx)
                or not 0 <= idx < 131072
            ):
                raise ValueError("Invalid probe")
            items.append((int(idx), int(ok), gap, margin))
        records.append(items)
    return {
        panel: summarize(records[i * 48 : (i + 1) * 48])
        for i, panel in enumerate(PANELS)
    }


def checked(rank, file=None):
    directory = root(rank)
    data = b.ref.STORE.load(file or marker(rank), config(rank))
    if (
        (directory / "swap.cpp").read_text() != source()
        or set(data) != {"program", "donors", "trials"}
        or data["program"] != checksum(directory / "observe")
        or data["donors"] != checksum(directory / "donors.bin")
        or set(data["trials"]) != set(variants(rank))
    ):
        raise ValueError("Different intervention")
    for name, result in data["trials"].items():
        path = directory / (name + ".bin")
        if result != {"sha256": checksum(path), "stats": statistics(path)}:
            raise ValueError("Changed intervention results")
    return data


def run(rank):
    if marker(rank).exists():
        return checked(rank)
    cfg = config(rank)
    directory = root(rank)
    directory.mkdir(exist_ok=True, parents=True)
    src, exe = directory / "swap.cpp", directory / "observe"
    src.write_text(source())
    rule_timed.build(src, exe)
    rows = probe.ids.checked()
    prompts = "".join(
        " ".join(map(str, [len(seq), *seq, a, z])) + "\n" for seq, a, z in rows
    )
    controls = prepare(rank, rows)
    data = {"program": checksum(exe), "donors": checksum(controls), "trials": {}}
    for name, expected in cfg["models"].items():
        unit = m.e if name == BASE else m.runtime()
        path = directory / (name + ".bin")
        tmp = path.with_suffix(".partial")
        with unit.temporary_model(name) as (file, sha):
            if sha != expected:
                raise ValueError("Different deployed student")
            subprocess.run(
                [exe, file, controls, tmp], input=prompts, text=True, check=True
            )
        stats = statistics(tmp)
        tmp.replace(path)
        data["trials"][name] = {"sha256": checksum(path), "stats": stats}
        print("Restored all probes", name, stats, flush=True)
    b.ref.STORE.save(marker(rank), cfg, data, lambda f: checked(rank, f))
    return checked(rank)


def jobs():
    from campaign import Work

    for rank in m.RANKS:
        trials = tuple(
            m.runtime().marker(k, p)
            for k in variants(rank)[1:]
            for p in m.e.test.PANELS
        )
        yield Work(
            "reasoning-choice-swap-" + rank,
            marker(rank),
            ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, rank),
            (probe.DONE, m.DONE, *trials),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
