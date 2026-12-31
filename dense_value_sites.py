"""Test the actual positional support of the fitted targets with live interventions."""

import mmap
import struct
import subprocess
import sys
from pathlib import Path

import dense_value_scope as scope
from binding_portable import checksum
from followups import row
from width_study import read

lesson = scope.lesson
base, c = lesson.base, lesson.c
CPP = Path("dense_value_sites.cpp")
MODES = ("wide", "standard", "donor", "selected", "remainder", "rotated", "exchanged")
START = "**Do the three fitted positions carry the decision?**"


def marker(k, label):
    return scope.marker(k, label).with_name(f"sites-{label}.json")


def build(k):
    root = lesson.root(k)
    head, tail = lesson.CPP.read_text().split("static bool observe(")
    if (
        not tail
        or head.count("void collect(") != 1
        or head.count('#include "pair.inc"') != 1
    ):
        raise ValueError("Changed position selector")
    (root / "selector.inc").write_text(head)
    (root / "sites.cpp").write_bytes(CPP.read_bytes())
    base.baseline.runner.e.m.p.p.BUILD.build(root / "sites.cpp", root / "sites")


def setup(k, label):
    panel, paths = lesson.layout.stage(k).setup(label)
    root = lesson.root(k)
    first = read(lesson.marker(k))
    if (
        first["config"]["source"] != checksum(lesson.CPP)
        or first["config"]["runner"] != checksum(root / "pair.inc")
        or first["config"]["panel"]["files"] != panel["files"]
        or (root / "selector.inc").read_text()
        != lesson.CPP.read_text().split("static bool observe(")[0]
    ):
        raise ValueError("Changed model or selector")
    return {
        "study": checksum(Path(__file__)),
        "source": checksum(CPP),
        "exe": checksum(root / "sites"),
        "runner": checksum(root / "pair.inc"),
        "selector": checksum(root / "selector.inc"),
        "trace": first["digest"],
        "reference": read(scope.marker(k, label))["digest"],
        "panel": panel,
    }, paths


def recorded(k):
    # Each example contains the contrast and absolute traces. Only read the indices.
    if checksum(lesson.trace(k)) != read(lesson.marker(k))["data"]["trace"]:
        raise ValueError("Changed selected positions")
    offset = lesson.L * lesson.STRIDES[0]
    stride = lesson.L * sum(lesson.STRIDES)
    block = lesson.STRIDES[1]
    width = (block - lesson.H) // lesson.P
    with (
        lesson.trace(k).open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm,
    ):
        if len(mm) != 4 * lesson.N * stride:
            raise ValueError("Changed trace length")
        return [
            [
                struct.unpack_from(
                    "<f", mm, 4 * (i * stride + offset + j * block + p * width)
                )[0]
                for j in range(lesson.L)
                for p in range(lesson.P)
            ]
            for i in range(lesson.N)
        ]


def decode(rows, ref, expected=None):
    if (
        len(rows) != lesson.N
        or len(ref) != lesson.N
        or expected is not None
        and len(expected) != lesson.N
    ):
        raise ValueError("Missing position comparison")
    for i, (xs, prev) in enumerate(zip(rows, ref, strict=True)):
        if (
            len(xs) != 85 + lesson.L * 3
            or len(prev) != 84
            or xs[84] not in range(lesson.L + 1)
        ):
            raise ValueError("Incomplete observation")
        for j in (0, 42):
            if xs[j : j + 18] != prev[j : j + 12] + prev[j + 30 : j + 36]:
                raise ValueError("Changed teacher, student or donor")
        ids = xs[85:]
        if expected is not None and ids != expected[i]:
            raise ValueError("Different positions from training")
        for j in range(0, len(ids), 3):
            a, b, t = ids[j : j + 3]
            if a not in range(61) or b not in range(61) or a == b or t != 61:
                raise ValueError("Invalid selector")
    parsed = base.orientations([v[:84] + [0.0] for v in rows], lesson.N)
    return [
        {m: values[q] for m, q in zip(MODES, base.RULES, strict=True)}
        for values in parsed
    ], sum(int(v[84]) for v in rows)


def checked(k, label, path=None):
    cfg, _ = setup(k, label)
    data = c.load(path or marker(k, label), cfg)
    ref = read(scope.marker(k, label))
    if base.digest(ref["data"]) != ref["digest"]:
        raise ValueError("Changed reference")
    return decode(data, ref["data"], recorded(k) if label == "first" else None)


def run(k, label):
    dest = marker(k, label)
    if dest.exists():
        return checked(k, label)
    scope.checked(k, label)
    if label == "first":
        build(k)
    cfg, files = setup(k, label)
    rows = [[lesson.N, *cfg["panel"]["base_parameters"]]]
    rows.extend(v[: 2 + 2 * v[0]] for v in base.prompts(label))
    text = "".join(" ".join(map(str, v)) + "\n" for v in rows)
    log = dest.with_suffix(".log")
    with log.open("w") as err:
        proc = subprocess.run(
            [lesson.root(k) / "sites", *files],
            input=text,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=err,
            env=base.baseline.runner.e.m.p.env(),
        )
    info = log.read_text(errors="replace")
    if proc.returncode or info.count("offloaded 27/27 layers to GPU") != 2:
        raise ValueError("Failed live position experiment " + info[-400:])
    data = [list(map(float, v.split())) for v in proc.stdout.splitlines()]
    c.save(dest, cfg, data, lambda path: checked(k, label, path))
    print("Verified position controls", k, label, flush=True)


def decision(h):
    full, selected, rest = (h[k] for k in ("donor", "selected", "remainder"))
    enough = (
        len(full[0] - selected[0]) <= 4
        and len(full[1] - selected[1]) <= 4
        and all(len(selected[0]) >= 12 + len(h[k][0]) for k in ("rotated", "exchanged"))
    )
    needed = len(full[0]) >= 12 + len(rest[0])
    return enough, needed


def evaluate(orders, answers, changes):
    a, b = [{m: base.effects(v, answers) for m, v in order.items()} for order in orders]
    joint = {k: tuple(u & v for u, v in zip(a[k], b[k], strict=True)) for k in MODES}
    passing = [
        not changes and all(decision(h)[q] for h in (a, b, joint)) for q in (0, 1)
    ]
    table = {}
    for m, (ok, equal, direction) in joint.items():
        table[m] = [
            len(direction),
            len(ok),
            len(a[m][0]),
            len(b[m][0]),
            len(equal),
            len(joint["donor"][0] - ok),
            len(joint["donor"][1] - equal),
        ]
    return table, passing


def report():
    rows, checks = [], []
    for label in ("first", "last"):
        for k in lesson.layout.FILES:
            if not marker(k, label).is_file():
                continue
            orders, changed = checked(k, label)
            gold = [a for _, a in base.cases.checked()]
            answers = [gold[j] for i in base.selected(label) for j in (i, i + 1)]
            table, passed = evaluate(orders, answers, changed)
            rows.extend(row(label, k, m, *xs) for m, xs in table.items())
            checks.append(
                row(label, k, changed, *["yes" if ok else "no" for ok in passed])
            )
    if not rows:
        return []
    return [
        START
        + " [Restore the exact donor at selected positions](ACTIVATIONS.md#did-we-train-on-the-positions-that-matter). Donor restores all 62, Selected three and Remainder the other 59. Rotated moves two of three, Exchanged gives each question the other version's selected values. Conflict and Equal count pairs of opening verdicts out of 96 in both orders. A and B count conflicts separately. Losses are relative to Donor.",
        "",
        "| Set | Layout | Sites | Direction | Conflict | A | B | Equal | Lost conflict | Lost equal |",
        "|---|---|---|" + "---:|" * 7,
        *rows,
        "",
        "Changed counts different selections after reversing order across 4,800 layer and pair combinations. Both panels must pass per layout.",
        "",
        "| Set | Layout | Changed | Sufficient | Necessary |",
        "|---|---|---:|---|---|",
        *checks,
        "",
    ]


def jobs():
    from campaign import Work

    for label in ("first", "last"):
        for k in lesson.layout.FILES:
            needs = [scope.marker(k, label), lesson.marker(k)]
            if label == "last":
                needs.append(marker(k, "first"))
            yield Work(
                "value-sites-" + k + "-" + label,
                marker(k, label),
                (*lesson.cap.d.CMD[:-1], "dense_value_sites.py", k, label),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
