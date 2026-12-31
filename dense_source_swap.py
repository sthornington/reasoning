"""Localize tool-selection damage via reversible exchanges of the retained channels."""

import math
import subprocess
import sys
from pathlib import Path
from statistics import fmean

import dense_source_cases as cases
from binding_portable import checksum
from skills_probe import digest
from width_study import read

rank, pack, c, ROOT = cases.rank, cases.pack, cases.c, cases.ROOT
s, p = rank.s, rank.p
CPP = Path(__file__).with_suffix(".cpp")
EXE, READY, FIT = ROOT / "swap", ROOT / "build.json", ROOT / "fit.json"
WIN, LOW, TWO = ARMS = ("best", "control", "two")
FULL = (1 << 26) - 1
PARTS = ((0, 4), (1, 2, 5, 6), (3,), (7,))


def runtime():
    return {"program": checksum(CPP), "native": p.runtime()}


def built(path=READY):
    doc = c.load(path, runtime())
    if doc != {"binary": checksum(EXE)}:
        raise ValueError("Source probe changed")
    return doc


def build():
    if READY.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    p.p.BUILD.build(CPP, EXE)
    if subprocess.check_output([str(EXE)], env=p.env(), text=True) != "Ready\n":
        raise ValueError("Runner failed")
    c.save(READY, runtime(), {"binary": checksum(EXE)}, built)


def mask(wide):
    pack.shape(wide)
    return FULL ^ sum(1 << j for j in wide)


def swaps(base):
    mask(base)
    result = []
    for group in rank.buckets():
        old = next(j for j in group if j in base)
        for new in group:
            if new != old:
                result.append((old, new))
    if len(result) != 20:
        raise ValueError("Incomplete exchange set")
    return result


def apply(base, *changes):
    before, after = zip(*changes, strict=True)
    keep = sorted((set(base) - set(before)) | set(after))
    if len(set(before)) != len(changes) or len(set(keep) - set(base)) != len(changes):
        raise ValueError("Overlapping swaps")
    mask(keep)
    return keep


def sweep(base):
    reference = mask(base)
    return [0, reference, *[mask(apply(base, x)) for x in swaps(base)], reference, 0]


def encode(inputs, masks, edit):
    lines = [f"{int(edit)} {len(inputs)} {len(masks)}"]
    if edit:
        for keep in pack.keep_ids():
            drop = sorted(set(range(33)) - set(keep))
            if len(drop) != 10:
                raise ValueError("Expected ten suppressed blocks")
            lines.append(" ".join(map(str, drop)))
    for prefix, _ in inputs:
        lines.append(" ".join(map(str, [len(prefix), *prefix])))
    lines.append(" ".join(map(str, masks)))
    return "\n".join(lines) + "\n"


def validate(rows, n):
    if len(rows) != n:
        raise ValueError("Missing actions")
    for action, losses in rows:
        if (
            type(action) is not int
            or not 0 <= action < 131072
            or len(losses) != 4
            or any(not isinstance(x, float) or not 0 <= x < 1e4 for x in losses)
            or math.fsum(math.exp(-x) for x in losses) > 1.000001
        ):
            raise ValueError("Bad token scores")
        if action in cases.TOKENS and losses[cases.TOKENS.index(action)] != min(losses):
            raise ValueError("Inconsistent winner")


def decode(text, masks, n):
    lines = text.splitlines()
    if len(lines) != len(masks) + 1 or lines[-1] != "VERIFIED" or masks[0] or masks[-1]:
        raise ValueError("Unverified comparison")
    data = {}
    for i, (k, line) in enumerate(zip(masks, lines[:-1], strict=True)):
        number, *raw = line.split()
        if int(number) != k or len(raw) != n * 5:
            raise ValueError("Wrong intervention")
        rows = [
            [int(raw[j]), list(map(float, raw[j + 1 : j + 5]))]
            for j in range(0, n * 5, 5)
        ]
        validate(rows, n)
        if i == len(masks) - 1:
            rows.reverse()
        if data.setdefault(k, rows) != rows:
            raise ValueError("Repeated intervention changed")
    return data


def measure(files, inputs, masks, name, edit):
    log = ROOT / (name + ".log")
    with log.open("w") as err:
        text = subprocess.check_output(
            [str(EXE), *map(str, files)],
            input=encode(inputs, masks, edit),
            text=True,
            env=p.env(),
            stderr=err,
        )
    if "offloaded 27/27 layers to GPU" not in log.read_text(errors="replace"):
        raise ValueError("Unexpected placement")
    return decode(text, masks, len(inputs))


def losses(inputs, rows):
    if not inputs or len(inputs) % 8 or len(rows) != len(inputs):
        raise ValueError("Unmatched contexts")
    result = []
    for i in range(0, len(rows), 8):
        values = [rows[j][1][cases.TOKENS.index(inputs[j][1])] for j in range(i, i + 8)]
        result.append([fmean(values[k] for k in part) for part in PARTS])
    return result


def cost(inputs, rows):
    return fmean(map(fmean, losses(inputs, rows)))


def select(base, values):
    changes = swaps(base)
    if len(values) != len(changes) or not all(math.isfinite(x) for x in values):
        raise ValueError("Missing costs")
    ordered = sorted(zip(values, changes, strict=True))
    first = ordered[0][1]
    low = next(pair for _, pair in reversed(ordered) if pair[0] == first[0])
    joint = next(pair for _, pair in ordered if pair[0] != first[0])
    return {
        WIN: apply(base, first),
        LOW: apply(base, low),
        TWO: apply(base, first, joint),
    }


def plans(inputs, base, records):
    if len(inputs) != cases.HALF or set(records) != set(sweep(base)):
        raise ValueError("Expected fitting partition")
    for rows in records.values():
        validate(rows, len(inputs))
    return select(
        base, [cost(inputs, records[mask(apply(base, x))]) for x in swaps(base)]
    )


def config():
    return {
        "code": checksum(Path(__file__)),
        "native": built(),
        "build": runtime(),
        "rank": read(pack.DONE)["digest"],
        "inputs": read(cases.INPUTS)["digest"],
        "base": s.files(s.WIDE)[1],
        "groups": rank.buckets(),
        "keep": digest(pack.keep_ids()),
    }


def frozen(path=FIT):
    inputs = cases.checked()[: cases.HALF]
    base = pack.checked()[rank.STRONG]["layers"]
    doc = c.load(path, config())
    records = {int(k): v for k, v in doc["records"].items()}
    if len(records) != len(doc["records"]) or doc["layers"] != plans(
        inputs, base, records
    ):
        raise ValueError("Changed selection")
    return doc["layers"], records


def fit():
    if FIT.exists():
        return frozen()
    inputs = cases.checked()[: cases.HALF]
    base = pack.checked()[rank.STRONG]["layers"]
    spec = config()
    files = s.verify(s.WIDE)
    rows = measure(files, inputs, sweep(base), "fit", True)
    choices = plans(inputs, base, rows)
    s.verify(s.WIDE)
    c.save(
        FIT,
        spec,
        {"records": {str(k): v for k, v in rows.items()}, "layers": choices},
        frozen,
    )
    print("Verified 20 exchanges", choices, flush=True)


def jobs():
    from campaign import Work

    cmd = (*rank.g.c.d.job().command[:-2], "dense_source_swap.py")
    yield Work(
        "source-swap-inputs",
        cases.INPUTS,
        ("./torch-run", "dense_source_cases.py"),
        (s.c.d.FIT,),
    )
    yield Work("source-swap-build", READY, (*cmd, "build"), (p.READY,))
    yield Work("source-swap-fit", FIT, (*cmd, "fit"), (READY, cases.INPUTS, pack.DONE))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"build": build, "fit": fit}[sys.argv[1]]()
