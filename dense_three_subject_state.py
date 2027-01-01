"""Read a fixed 28-coordinate subset at the candidate or its predecessor."""

import sys
from functools import cache
from pathlib import Path

import dense_three_subject_pool as pool
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

s, d, cap = pool.s, pool.d, pool.cap
SCRIPT = Path(__file__)
ROOT = pool.ROOT / "state"
SHAPE = 28
SIZE = cap.SIZE + 4 * cap.LENGTH * SHAPE
N = 1536


def program(k):
    src = cap.runner.make(k, True)
    line = "            raw.write(reinterpret_cast<const char*>(u.data()),512*sizeof(Bridge::Contact));"
    if src.count(line) != 1:
        raise ValueError("Changed contact capture")
    return src.replace(
        line,
        line
        + """
            std::array<std::array<float,28>,512> local{};
            const auto &x=bridge.cache[1];
            for(size_t j=0;j<x.size();++j)
                for(size_t i=0;i<28;++i)
                    local[j][i]=x[j][6*i+3];
            raw.write(reinterpret_cast<const char*>(local.data()),sizeof(local));""",
    )


probe = isolated(cap.runner.probe)
probe.ROOT, probe.program, probe.SCRIPT = ROOT / "measure", program, SCRIPT
reader = probe.native(cap.runner.LOGIC)
stage = isolated(d.old)
stage.ROOT, stage.SCRIPT, stage.native = ROOT / "rows", SCRIPT, reader
stage.N, stage.STRIDE, stage.REPEATS = N, SIZE, tuple(range(2, N, 37))
stage.fit = cap.stage.fit
marker = stage.marker
check = stage.checked


def selected():
    original = range(d.N - d.HELD, d.N)
    reordered = range(d.TRAIN, d.TRAIN + d.HELD)
    return [
        (a, i)
        for a, part in (
            (0, range(d.TRAIN)),
            (0, original),
            (0, reordered),
            (1, range(s.panel.N)),
        )
        for i in part
        if i & 4
    ]


@cache
def inputs():
    source = [d.inputs(), s.panel.inputs()]
    items = [source[a][i] for a, i in selected()]
    if len(items) != N or len(set(map(tuple, items))) != N:
        raise ValueError("Unmatched positions")
    return items


def config(c):
    return {
        "script": checksum(SCRIPT),
        "baseline": cap.config(c),
        "reader": reader.built(),
        "initial": read(cap.marker(c))["digest"],
        "moved": read(s.source(c))["digest"],
        "fits": read(pool.marker(c))["digest"],
    }


def checked(c, file=None):
    path = check(c, file)
    with (
        path.open("rb") as sample,
        cap.checked(c).open("rb") as first,
        s.verified(c).open("rb") as second,
    ):
        for (a, i), x in zip(selected(), inputs(), strict=True):
            original = second if a else first
            original.seek(i * cap.SIZE)
            if sample.read(cap.SIZE) != original.read(cap.SIZE):
                raise ValueError("Earlier activations changed")
            k = (len(x) - 2) * SHAPE * 4
            sample.seek(k, 1)
            if any(sample.read(SIZE - cap.SIZE - k)):
                raise ValueError("Nonzero padded activation")
    return path


stage.inputs, stage.config, stage.checked = inputs, config, checked


def build():
    from campaign import Work

    return Work(
        "subject-map-state-build",
        reader.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (cap.runner.reader.BUILD,),
    )


def job(c):
    from campaign import Work

    return Work(
        "subject-map-state-" + c,
        marker(c),
        (*cap.job(c).command[:-2], SCRIPT.name, c),
        (reader.BUILD, pool.marker(c), s.source(c)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            reader.build()
            reader.built()
        else:
            stage.ROOT.mkdir(exist_ok=True, parents=True)
            stage.run(sys.argv[1])
