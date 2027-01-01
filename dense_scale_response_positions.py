"""Cross the edited last position and earlier history on exactly the same prompts."""

import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import dense_scale_factor_null as zero
import dense_scale_response_native as native
import dense_scale_response_trial as trial
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
p, tr, d = native.probe.p, native.tr, trial.d
j, c = tr.j, tr.c
ROOT = native.ROOT
EDITS = (d.solve.AIM, d.REF, d.COPY)
EARLY, LATE = "early", "late"
N = 1056
DUP = tuple(range(0, N, 48))
RAW_SIZE = p.REC.size * len(native.ARMS)
STRIDE = RAW_SIZE + p.VEC.size


def marker(m, position):
    if m not in EDITS or position not in (EARLY, LATE):
        raise ValueError("Unknown exchange")
    return ROOT / (m + "-" + position + ".json")


def prompts():
    rows = [seq for panel in tr.PANEL for seq in tr.inputs()[panel]]
    if len(rows) != N or len({tuple(k) for k in rows}) != N:
        raise ValueError("Changed prompts")
    return rows


def config(m, position):
    marker(m, position)
    return {
        "driver": checksum(SCRIPT),
        "parser": checksum(p.SCRIPT),
        "native": native.checked(),
        "which": m,
        "position": position,
        "model": d.deployment(m)[1],
        "zero": d.deployment(d.ZERO)[1],
        "control": read(zero.stage().marker(d.ZERO))["digest"],
        "direct": [
            read(trial.stage(k).marker(c.RESET))["digest"] for k in tr.trial.PRIMARY
        ],
        "prompts": digest(prompts()),
        "previous": read(marker(m, EARLY))["digest"] if position == LATE else None,
    }


def slices(path):
    with path.open("rb") as f:
        if path.stat().st_size != (N + len(DUP)) * STRIDE:
            raise ValueError("Truncated exchanges")
        first = {}
        for k in range(N + len(DUP)):
            piece = f.read(STRIDE)
            if k in DUP:
                first[k] = piece
            if k >= N and first[DUP[k - N]] != piece:
                raise ValueError("Repeated exchange changed")
            yield piece[:RAW_SIZE], piece[RAW_SIZE:]


def zero_vectors():
    stride = tr.c.trace.stride(c.W)
    with zero.stage().marker(d.ZERO).with_suffix(".bin").open("rb") as f:
        for i in (*range(N), *DUP):
            f.seek(i * stride + (p.SITE - 1) * p.VEC.size)
            yield f.read(p.VEC.size), f.read(p.VEC.size)


def replacements(m, position, file):
    previous = (
        iter(slices(marker(m, EARLY).with_suffix(".bin"))) if position == LATE else None
    )
    for x, y in zero_vectors():
        file.write(x)
        file.write(next(previous)[1] if previous is not None else y)
        # Scratch initialized to a finite value, overwritten by the first pass.
        file.write(y)
    file.flush()
    return checksum(Path(file.name))


def decode(path, position):
    rows = list(slices(path))
    if position == LATE:
        expected = zero.stage().checked(d.ZERO)["rows"][:N]
        if any(
            row[1] != orig[1] for row, orig in zip(rows, zero_vectors(), strict=True)
        ):
            raise ValueError("Baseline residual changed after reversal")
    else:
        expected = [
            tr.c.trace.REC.unpack(packet[: p.REC.size - 4]) for packet, _ in rows[:N]
        ]
    # The same native score format, now with a single non-self substitution.
    from types import SimpleNamespace

    parser = j.d.previous.isolate(p)
    parser.native = SimpleNamespace(ARMS=native.ARMS)
    return parser.decode(b"".join(packet for packet, _ in rows), expected, DUP)


def checked(m, position, file=None):
    dest = marker(m, position)
    data = j.c.load(file or dest, config(m, position))
    path = dest.with_suffix(".bin")
    if (
        checksum(path) != data["hash"]
        or not 0 < data["seconds"] < 3600
        or len(data["replacements"]) != 64
    ):
        raise ValueError("Invalid exchange")
    return decode(path, position)


def run(m, position):
    dest = marker(m, position)
    if dest.is_file():
        return checked(m, position)
    if position == LATE:
        checked(m, EARLY)
    cfg = config(m, position)
    zero.stage().checked(d.ZERO, verify=True)
    w, info, paths = d.deployment(m if position == EARLY else d.ZERO)
    tr.r.t.a.verify(info, paths)
    qs = prompts()
    with NamedTemporaryFile(dir=ROOT) as out:
        sha = replacements(m, position, out)
        temp, seconds = tr.c.base.native.execute(
            w, paths, qs + [qs[i] for i in DUP], native.EXE, dest, extra=(out.name,)
        )
        if sha != checksum(Path(out.name)):
            raise ValueError("Replacements changed")
    tr.r.t.a.verify(info, paths)
    decode(temp, position)
    raw = dest.with_suffix(".bin")
    temp.replace(raw)
    doc = {"hash": checksum(raw), "replacements": sha, "seconds": seconds}
    j.c.save(dest, cfg, doc, lambda f: checked(m, position, f))
    print(
        "Verified full-position comparisons",
        m,
        position,
        len(qs),
        round(seconds, 2),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield native.job()
    deps = [
        native.BUILD,
        zero.stage().marker(d.ZERO),
        d.HELD,
        *(trial.stage(k).marker(c.RESET) for k in tr.trial.PRIMARY),
    ]
    for m in EDITS:
        for position in (EARLY, LATE):
            dest = marker(m, position)
            yield Work(
                "response-position-" + m + "-" + position,
                dest,
                (*j.c.d.job().command[:-2], SCRIPT.name, m, position),
                tuple(deps),
            )
            deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
