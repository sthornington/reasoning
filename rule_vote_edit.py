"""Change the signed comparison at two tied Q6_K rows, using Select only."""

import math
import os
import shutil
import struct
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

import rule_verdict_grid as g
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

v, f = g.v, g.f
PARENT = v.PARENT
ROOT = g.ROOT / "votes"
DONE = ROOT / "fit.json"
SOURCE = Path("rule_vote_table.cpp")
EXE = g.ROOT / "vote-table"
ARMS = ("vote-margin", "vote-reverse", "vote-mean")
reset = "vote-restored"
CONTROLS = {k: (PARENT, *(i for i in ARMS if i != k)) for k in ARMS}
TOKENS = (v.YES, v.NO)
WIDTH = 2520
DIM = 3072
CAP = 0.12
MARGIN = 2.0
PENALTY = 0.001
dot = math.sumprod


def norm(x):
    return math.sqrt(dot(x, x))


def project(guesses, guards):
    """Keep the change in the orthogonal complement of the tool openings."""
    basis = []
    for j, x in enumerate([*guards, *guesses]):
        z = list(x)
        for _ in range(2):
            for u in basis:
                p = dot(z, u)
                z = [a - p * b for a, b in zip(z, u, strict=True)]
        if j < len(guards):
            length = norm(z)
            if not length > 1e-8:
                raise ValueError("Singular tool controls")
            basis.append([q / length for q in z])
        else:
            yield z


def margin_fit(x, targets):
    """Dual coordinate ascent for a regularized squared hinge on score shifts."""
    if not x or len(targets) != len(x):
        raise ValueError("No matched observations")
    gram = [[dot(a, b) for b in x] for a in x]
    penalty = PENALTY * math.fsum(gram[i][i] for i in range(len(x))) / len(x)
    if not 0 < penalty < math.inf:
        raise ValueError("Invalid energy")
    dual = [0.0] * len(x)
    for step in range(10000):
        peak = 0.0
        for i, row in enumerate(gram):
            gradient = targets[i] - dot(dual, row) - penalty * dual[i]
            new = max(0.0, dual[i] + gradient / (row[i] + penalty))
            peak = max(peak, abs(new - dual[i]) * (row[i] + penalty))
            dual[i] = new
        if peak < 1e-8:
            break
    else:
        raise ValueError("Margin fit did not converge")
    return [dot(column, dual) for column in zip(*x, strict=True)], step + 1


def solve(states, guards):
    if len(states) != 48 or len(guards) != 24:
        raise ValueError("Unexpected training set")
    raw = [r[:-4] for r in states]
    tools = [r[:-4] for r in guards]
    x = list(project(raw, tools))
    signs = [-1, 1, 1, -1] * 12
    margins = [f.margin(r[-4:]) for r in states]
    change, sweeps = margin_fit(
        [[y * a for a in r] for y, r in zip(signs, x, strict=True)],
        [MARGIN - y * m for y, m in zip(signs, margins, strict=True)],
    )
    mean = [math.fsum(a) / len(x) for a in zip(*x, strict=True)]
    coef = -math.fsum(margins) / len(x) / dot(mean, mean)
    pooled = [coef * a for a in mean]

    def half(u):
        scale = max(2.0, norm(u) / CAP)
        return [a / scale for a in u]

    fit = half(change)
    return (fit, [-a for a in fit], half(pooled)), sweeps


def loc(j):
    i, idx = divmod(j, 256)
    block = 210 * i
    group, k = divmod(idx, 128)
    q, lane = divmod(k, 32)
    return (
        block + 64 * group + 32 * (q % 2) + lane,
        4 * (q // 2),
        block + 128 + 32 * group + lane,
        2 * q,
    )


def unpack(raw):
    if len(raw) != WIDTH:
        raise ValueError("Wrong row size")
    codes = []
    steps = []
    for j in range(DIM):
        a, b, c, d = loc(j)
        start = 210 * (j // 256)
        step = (
            struct.unpack_from("<e", raw, start + 208)[0]
            * struct.unpack_from("b", raw, start + 192 + (j % 256) // 16)[0]
        )
        code = ((raw[a] >> b) & 15) + 16 * ((raw[c] >> d) & 3) - 32
        if not math.isfinite(step):
            raise ValueError("Invalid Q6_K scale")
        codes.append(code)
        steps.append(step)
    return codes, steps


def pack(raw, codes):
    if len(codes) != DIM or len(raw) != WIDTH:
        raise ValueError("Short edit")
    out = bytearray(raw)
    for j, n in enumerate(codes):
        if not -32 <= n <= 31:
            raise ValueError("Outside six-bit range")
        a, b, c, d = loc(j)
        out[a] = (out[a] & ~(15 << b)) | (((n + 32) & 15) << b)
        out[c] = (out[c] & ~(3 << d)) | (((n + 32) >> 4) << d)
    if unpack(out) != (list(codes), unpack(raw)[1]):
        raise ValueError("Did not round trip")
    return bytes(out)


def rounded(raw, desired, states=()):
    codes, steps = unpack(raw)

    def step(n, h, y):
        room = min(31 - n, n + 32)
        return max(-room, min(room, round(y / h))) if h else 0

    moves = [step(*args) for args in zip(codes, steps, desired, strict=True)]
    if states:
        residual = [
            dot(x, desired) - dot(x, [h * m for h, m in zip(steps, moves, strict=True)])
            for x in states
        ]
        cols = list(zip(*states, strict=True))
        costs = [dot(x, x) * h * h for x, h in zip(cols, steps, strict=True)]
        for _ in range(64):
            best = 1e-12
            for i, (x, h, c) in enumerate(zip(cols, steps, costs, strict=True)):
                proj = h * dot(x, residual)
                gain = 2 * abs(proj) - c
                if gain > best:
                    jump = 1 if proj > 0 else -1
                    if abs(moves[i] + jump) <= min(31 - codes[i], 32 + codes[i]):
                        best, idx, direction = gain, i, jump
            if best == 1e-12:
                break
            moves[idx] += direction
            residual = [
                r - direction * steps[idx] * z
                for r, z in zip(residual, cols[idx], strict=True)
            ]
    return pack(raw, [n + m for n, m in zip(codes, moves, strict=True)]), [
        m * h for m, h in zip(moves, steps, strict=True)
    ]


def model(arm):
    if arm not in ARMS:
        raise ValueError("Unknown vote file")
    return ROOT / (arm + ".gguf")


def path(arm):
    model(arm)
    return v.ADAPTER


def build():
    lib = v.runner.BUILD
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-Wall",
            "-O3",
            f"-I{lib.LIB / 'ggml/include'}",
            f"-L{lib.BIN}",
            f"-Wl,-rpath,{lib.BIN}",
            str(SOURCE),
            "-lggml-cpu",
            "-lggml-base",
            "-o",
            str(EXE),
        ],
        check=True,
    )


def rows():
    at = int(subprocess.check_output([EXE, v.BASE]))
    positions = [at + WIDTH * i for i in TOKENS]
    with v.BASE.open("rb") as h:
        result = []
        for offset in positions:
            h.seek(offset)
            result.append(h.read(WIDTH))
    subprocess.run(
        [v.HEAD, v.BASE, ROOT / "reference.bin", "extract"],
        check=True,
        stdout=subprocess.PIPE,
    )
    _, yes, no = f.VECTOR.iter_unpack((ROOT / "reference.bin").read_bytes())
    for raw, ref in zip(result, (yes, no), strict=True):
        x, s = unpack(raw)
        if f.VECTOR.pack(*(a * b for a, b in zip(x, s, strict=True))) != f.VECTOR.pack(
            *ref
        ):
            raise ValueError("Mismatch against ggml Q6_K decoder")
    return positions, result


def check_only(parent, copy, patches):
    if (
        copy.stat().st_size != parent.stat().st_size
        or parent.resolve() == copy.resolve()
    ):
        raise ValueError("Bad file identity")
    with parent.open("rb") as a, copy.open("rb") as b:
        for at, old, new in [*sorted(patches), (parent.stat().st_size, b"", b"")]:
            if at < a.tell() or len(old) != len(new) or (old and old == new):
                raise ValueError("Bad row")
            while a.tell() < at:
                take = min(at - a.tell(), 4 << 20)
                if a.read(take) != b.read(take):
                    raise ValueError("Changed unrelated weights")
            if a.read(len(old)) != old or b.read(len(new)) != new:
                raise ValueError("Wrong row")


def export(name, patches):
    with NamedTemporaryFile(dir=ROOT, delete=False) as out:
        tmp = Path(out.name)
    try:
        shutil.copyfile(v.BASE, tmp)
        with tmp.open("r+b") as out:
            for at, _, new in patches:
                out.seek(at)
                out.write(new)
        check_only(v.BASE, tmp, patches)
        tmp.replace(model(name))
    finally:
        tmp.unlink(missing_ok=True)
    return checksum(model(name))


def select():
    training = f.capture_rows(g.TRACE, g.N * 6)
    return [r for i, r in enumerate(training) if i % 6 < 4], f.capture_rows(f.BASE, 48)[
        24:48
    ]


def changes():
    samples, tools = select()
    positions, raw = rows()
    desired, sweeps = solve(samples, tools)
    out = {}
    moves = []
    for name, request in zip(ARMS, desired, strict=True):
        patches = []
        delta = []
        for s, bits, at in zip((1, -1), raw, positions, strict=True):
            repl, shift = rounded(
                bits, [s * j for j in request], [r[:-4] for r in samples + tools]
            )
            patches.append((at, bits, repl))
            delta.append(shift)
        moves.append(delta)
        eff = [a - b for a, b in zip(*delta, strict=True)]
        stats = {
            "target": norm(request),
            "changes": [sum(bool(j) for j in x) for x in delta],
            "norm": [norm(x) for x in delta],
            "opening": max(abs(dot(r[:-4], eff)) for r in tools),
            "sweeps": sweeps,
        }
        out[name] = (stats, patches)
    if moves[0] != [[-d for d in y] for y in moves[1]]:
        raise ValueError("Reverse quantization failed")
    return out


def config():
    return {
        "version": 1,
        "grid": g.validate_trace(),
        "select": checksum(f.BASE),
        "source": checksum(SOURCE),
        "binary": checksum(EXE),
        "margin": MARGIN,
        "penalty": PENALTY,
        "cap": CAP,
        "steps": 64,
        "tokens": list(TOKENS),
        "arms": list(ARMS),
    }


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data["files"]) != set(ARMS)
    ):
        raise ValueError("Changed tied-row fit")
    base = v.p.records()["files"][PARENT]
    seen = {base["model"]}
    for arm, item in data["files"].items():
        if (
            item["model"] in seen
            or len(item["model"]) != 64
            or any(
                item[k] != base[k]
                for k in ("widths", "bytes", "parameters", "adapter", "sha256")
            )
            or model(arm).stat().st_size + path(arm).stat().st_size != item["bytes"]
            or not all(0 < s <= DIM for s in item["changes"])
            or not all(0 < h < math.inf for h in item["norm"])
            or not 0 < item["target"] <= CAP + 1e-8
        ):
            raise ValueError("Bad vote row or cost")
        seen.add(item["model"])
    for k in ("changes", "norm", "opening", "target"):
        if data["files"][ARMS[0]][k] != data["files"][ARMS[1]][k]:
            raise ValueError("Different reverse cost")
    return data


def checked():
    data = records()
    if f.identity() != config()["grid"]["identity"]:
        raise ValueError("Wrong parent")
    for k, (stats, edits) in changes().items():
        rec = data["files"][k]
        if (
            any(vv != rec[key] for key, vv in stats.items())
            or checksum(model(k)) != rec["model"]
        ):
            raise ValueError("Different replay")
        check_only(v.BASE, model(k), edits)
    return data


def run():
    from memory_watch import GIB, available

    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or available() < 28 * GIB
        or shutil.disk_usage(g.ROOT).free < 10 * GIB
    ):
        raise RuntimeError("Need CPU and headroom")
    ROOT.mkdir(exist_ok=True)
    if DONE.is_file():
        raise ValueError("Use verify for existing fit")
    build()
    cfg = config()
    f.checked()
    if cfg["grid"]["identity"] != f.identity():
        raise ValueError("Changed parent")
    base = v.p.records()["files"][PARENT]
    files = {}
    for k, (stats, edits) in changes().items():
        print("Packed", k, stats, flush=True)
        if not all(stats["changes"]):
            raise ValueError("Null treatment")
        files[k] = {
            **{
                j: base[j]
                for j in ("widths", "bytes", "parameters", "adapter", "sha256")
            },
            **stats,
            "model": export(k, edits),
        }
    if config() != cfg or cfg["grid"]["identity"] != f.identity():
        raise ValueError("Changed inputs")
    data = {"files": files}
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)
    print("Verified exports", flush=True)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["fit"]:
        run()
    elif sys.argv[1:] == ["verify"]:
        checked()
        print("Reproduced all packed rows")
    else:
        raise SystemExit("Use fit or verify")
