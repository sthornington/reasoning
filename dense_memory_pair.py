"""Transplant only the paired change in live K and V across a physical width cut."""

import math
import subprocess
import sys
from pathlib import Path

import dense_curve_trial as baseline
import dense_source_tap as tap
from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read

pack, panel = baseline.pack, baseline.panel
cases = panel.cases
c = pack.parts.c
ROOT = pack.ROOT / "memory"
CPP = Path("dense_memory_pair.cpp")
EXE = ROOT / "probe"
PANELS = ("smoke", "first", "last")
RULES = ("wide", "standard", "keys", "values", "both", "reverse", "wrong")
START = "**Does replacing the change in attention memory rescue a change of mind?**"


def marker(label):
    if label not in PANELS:
        raise ValueError("Wrong panel")
    return ROOT / (label + ".json")


def selected(label):
    if label == "smoke":
        return [0, 4]
    start = {"first": 0, "last": cases.HALF}[label]
    return list(range(start, start + cases.HALF, 2))


def prompts(label):
    xs = cases.checked()
    for i in selected(label):
        a, b, u, v = [xs[i ^ q][0] for q in (0, 1, 12, 13)]

        def diff(x, y):
            return [j for j, (s, t) in enumerate(zip(x, y, strict=True)) if s != t]

        (pos,) = diff(a, b)
        if (
            diff(u, v) != [pos]
            or not pos < min(diff(a, u))
            or len(diff(a, u)) != 2
            or diff(a, u) != diff(b, v)
            or len(a) > 256
        ):
            raise ValueError("Incorrect donor alignment")
        yield [len(a), pos, *a, *b, *u, *v]


def setup(label):
    src = tap.cap.stage(tap.WIDE)
    info, large = src.prior.pack.verify(tap.WIDE)
    small, files = pack.verify(pack.STANDARD)
    width, donor = src.shape(info)
    w, receiver = tap.cap.source.shape(pack.small.checked()[pack.SMALL])
    if (width, w) != (8448, 2816) or (cases.n.YES, cases.n.NO) != (57445, 14089):
        raise ValueError("Wrong layouts")
    return {
        "study": checksum(Path(__file__)),
        "code": checksum(CPP),
        "exe": checksum(EXE),
        "runtime": src.e.m.p.runtime(),
        "inputs": read(cases.READY)["digest"],
        "tasks": digest(list(prompts(label))),
        "large": [info[k] for k in ("model", "adapter")],
        "small": [small[k] for k in ("model", "adapter")],
        "base_parameters": [donor, receiver],
        "panel": label,
    }, (*large, *files)


def parse(rows, n):
    if len(rows) != n:
        raise ValueError("Incorrect pair count")
    data = {k: [] for k in RULES}
    for raw in rows:
        if (
            len(raw) != 43
            or not all(math.isfinite(v) for v in raw)
            or not 0 <= raw[-1] < 1e-6
        ):
            raise ValueError("Missing or inaccurate intervention")
        for j, k in enumerate(RULES):
            for start in [6 * j, 6 * j + 3]:
                t, a, b = raw[start : start + 3]
                if (
                    not 0 <= t < 131072
                    or int(t) != t
                    or (t == cases.n.YES and a < b)
                    or (t == cases.n.NO and a > b)
                ):
                    raise ValueError("Wrong verdict")
                data[k].append((int(t), a - b))
    return data


def orientations(rows, n):
    if len(rows) != n or any(len(row) != 85 for row in rows):
        raise ValueError("Missing second sequence order")
    return [parse([v[i : i + 42] + [v[-1]] for v in rows], n) for i in (0, 42)]


def checked(label, path=None):
    record = c.load(path or marker(label), setup(label)[0])
    if label == "first":
        sample = c.load(marker("smoke"), setup("smoke")[0])
        if sample != [record[0], record[2]]:
            raise ValueError("Smoke pairs did not reproduce")
    return orientations(record, len(selected(label)))


def run(label):
    if marker(label).exists():
        return checked(label)
    ROOT.mkdir(parents=True, exist_ok=True)
    if label == "smoke":
        baseline.runner.e.m.p.p.BUILD.build(CPP, EXE)
    cfg, files = setup(label)
    pairs = list(prompts(label))
    data = [[len(pairs), *cfg["base_parameters"]], *pairs]
    text = "".join(" ".join(map(str, q)) + "\n" for q in data)
    logfile = marker(label).with_suffix(".log")
    rows = []
    with (
        logfile.open("w") as err,
        subprocess.Popen(
            [EXE, *files],
            env=baseline.runner.e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        out, _ = proc.communicate(text)
        for line in out.splitlines():
            rows.append(list(map(float, line.split())))

        if proc.wait() != 0:
            raise RuntimeError(
                "Failed live intervention: "
                + logfile.read_text(errors="replace")[-380:]
            )
    if logfile.read_text(errors="replace").count("offloaded 27/27 layers to GPU") != 2:
        raise ValueError("Expected two GPU deployments")
    orientations(rows, len(pairs))
    c.save(marker(label), cfg, rows, lambda path: checked(label, path))
    print(
        "Verified sequence isolation, self replay, order and rollback",
        label,
        len(pairs),
        flush=True,
    )


def effects(values, answers):
    if len(answers) != len(values) or len(values) % 2:
        raise ValueError("Missing paired outputs")
    ok, order, equal = set(), set(), set()
    for i in range(0, len(values), 2):
        conflict = answers[i] != answers[i + 1]
        if conflict and (
            (values[i][1] - values[i + 1][1]) * (1 if answers[i] == cases.n.YES else -1)
            > 0
        ):
            order.add(i // 2)
        if all(values[j][0] == answers[j] for j in (i, i + 1)):
            (ok if conflict else equal).add(i // 2)
    return ok, equal, order


def compare(scores, k):
    new, same, order = scores[k]
    old, stable, _ = scores["standard"]
    deltas = [
        sum((i in new) - (i in old) for i in range(j, j + 16))
        for j in range(0, 192, 16)
    ]
    return [
        len(order),
        len(new),
        len(new - old),
        len(old - new),
        sum(d > 0 for d in deltas),
        len(same),
        len(same - stable),
        len(stable - same),
    ]


def passed(scores):
    both = compare(scores, "both")
    return (
        both[2] - both[3] >= 12
        and both[4] >= 8
        and both[7] == 0
        and all(both[1] > len(scores[k][0]) for k in ("wrong", "reverse"))
    )


def report():
    rows = []
    for label in PANELS[1:]:
        if not marker(label).exists():
            continue
        vals = checked(label)
        gold = [v for _, v in cases.checked()]
        targets = [gold[j] for i in selected(label) for j in (i, i + 1)]
        if sum(x != y for x, y in zip(targets[::2], targets[1::2], strict=True)) != 96:
            raise ValueError("Unbalanced changes")
        paired = [{k: effects(v, targets) for k, v in batch.items()} for batch in vals]

        def common(k, i, paired=paired):
            return paired[0][k][i] & paired[1][k][i]

        robust = {k: tuple(common(k, i) for i in range(3)) for k in RULES}
        qualify = all(passed(v) for v in [*paired, robust])
        for k in RULES:
            status = ("yes" if qualify else "no") if k == "both" else "—"
            inconsistent = sum(
                x[0] != y[0] for x, y in zip(vals[0][k], vals[1][k], strict=True)
            )
            rows.append(
                row(
                    label,
                    k,
                    *compare(robust, k),
                    *(len(z[k][0]) for z in paired),
                    inconsistent,
                    status,
                )
            )
    if not rows:
        return []
    return [
        START
        + " [Replace paired differences only](ACTIVATIONS.md#can-the-change-in-attention-memory-survive-a-cut-across-the-network). Compare the 3.25B Wide Joint donor and 2.20B Standard. Order measures the direction of movement of the YES versus NO margin over 96 conflict pairs. Conflict and Equal require both actual opening tokens to be correct. Each has 96 pairs. Gains and losses compare to Standard. Up counts stations with a net gain in conflicting pairs. Count successes common to both batch positions. A and B show conflict counts in each separate order. Changed counts opening tokens that differed when the sequences traded positions. Pass requires the original criterion in each order and on their intersection. This test needs the donor and both questions together.",
        "",
        "| Set | Source | Order | Conflict | Gained | Lost | Up | Equal | Gained | Lost | A | B | Changed | Pass |",
        "|---|---|" + "---:|" * 11 + "---|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    for i, k in enumerate(PANELS):
        needs = (cases.READY, pack.DONE, tap.cap.stage(tap.WIDE).marker(tap.WIDE))
        if i:
            needs += (marker(PANELS[i - 1]),)
        yield Work(
            "memory-pair-" + k,
            marker(k),
            (*tap.cap.d.CMD[:-1], "dense_memory_pair.py", k),
            needs,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
