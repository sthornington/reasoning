"""Decompose cross-width value transfers and save pre-projection fitting inputs."""

import math
import subprocess
import sys
from pathlib import Path

import dense_memory_layout as layout
from binding_portable import checksum
from followups import row
from width_study import read

base, cap = layout.base, layout.cap
c = base.c
CPP = Path("dense_value_lesson.cpp")
N, L, H, D, P = 192, 25, 3072, 1024, 3
MODES = ("wide", "standard", "contrast", "center", "full", "swapped")
STRIDES = tuple(P * (1 + 2 * H + count * D) + H for count in (1, 2))
START = "**Does transferring the shared part of the values change the answer?**"


def root(k):
    if k not in layout.FILES:
        raise ValueError("Unknown layout")
    return base.ROOT / k / "lessons"


def marker(k):
    return root(k) / "lesson.json"


def trace(k):
    return root(k) / "features.f32"


def build(k):
    # Reuse the frozen runner including its exact contrast and replay checks.
    folder = root(k)
    folder.mkdir(exist_ok=True, parents=True)
    code, body = base.CPP.read_text().split("int main(")
    if (
        not body
        or code.count("cp.cb_eval=hook;") != 1
        or code.count("struct Model {") != 1
    ):
        raise ValueError("Paired runner changed")
    code = code.replace("cp.cb_eval=hook;", "cp.cb_eval=observe;").replace(
        "struct Model {",
        "static bool observe(ggml_tensor *,bool,void *);\nstruct Model {",
    )
    (folder / "pair.inc").write_text(code)
    source = folder / "lesson.cpp"
    source.write_bytes(CPP.read_bytes())
    base.baseline.runner.e.m.p.p.BUILD.build(source, folder / "capture")


def setup(k):
    src = layout.stage(k)
    cfg, files = src.setup("first")
    return {
        "study": checksum(Path(__file__)),
        "source": checksum(CPP),
        "runner": checksum(root(k) / "pair.inc"),
        "program": checksum(root(k) / "capture"),
        "reference": read(src.marker("first"))["digest"],
        "panel": cfg,
    }, files


def decode(rows, before):
    if len(rows) != N or len(before) != N:
        raise ValueError("Incomplete first panel")
    results = [{k: [] for k in MODES} for _ in range(2)]
    for data, ref in zip(rows, before, strict=True):
        if len(data) != 72 or len(ref) != 85 or not all(map(math.isfinite, data)):
            raise ValueError("Wrong observation")
        for i, out in enumerate(results):
            x = data[36 * i : 36 * i + 36]
            y = ref[42 * i : 42 * i + 42]
            if x[:18] != y[:12] + y[18:24]:
                raise ValueError("Failed donor, student or contrast replay")
            for j, name in enumerate(MODES):
                for h in (6 * j, 6 * j + 3):
                    t, a, b = x[h : h + 3]
                    if (
                        not 0 <= t < 131072
                        or t != int(t)
                        or (t == base.cases.n.YES and a < b)
                        or (t == base.cases.n.NO and b < a)
                    ):
                        raise ValueError("Inconsistent verdict scores")
                    out[name].append((int(t), a - b))
    return results


def checked(k, path=None, verify_trace=True):
    cfg, _ = setup(k)
    data = c.load(path or marker(k), cfg)
    if trace(k).stat().st_size != 4 * N * L * sum(STRIDES) or (
        verify_trace and checksum(trace(k)) != data["trace"]
    ):
        raise ValueError("Incomplete features")
    ref = c.load(layout.stage(k).marker("first"), cfg["panel"])
    return decode(data["rows"], ref)


def run(k):
    if marker(k).is_file():
        return checked(k)
    layout.stage(k).checked("first")
    build(k)
    cfg, files = setup(k)
    rows = [[N, *cfg["panel"]["base_parameters"]]]
    for raw in base.prompts("first"):
        rows.append(raw[: 2 + 2 * raw[0]])
    if len(rows) != N + 1:
        raise ValueError("Wrong training panel")
    text = "".join(" ".join(map(str, v)) + "\n" for v in rows)
    logfile = root(k) / "capture.log"
    with logfile.open("w") as err:
        p = subprocess.run(
            [root(k) / "capture", *files, trace(k)],
            check=False,
            input=text,
            env=base.baseline.runner.e.m.p.env(),
            text=True,
            stdout=subprocess.PIPE,
            stderr=err,
        )
    log = logfile.read_text(errors="replace")
    if p.returncode or log.count("offloaded 27/27 layers to GPU") != 2:
        raise ValueError("Failed value capture " + log[-500:])
    data = {
        "trace": checksum(trace(k)),
        "rows": [list(map(float, v.split())) for v in p.stdout.splitlines()],
    }
    c.save(marker(k), cfg, data, lambda path: checked(k, path))
    print("Verified both orders, self replay, contrast, rollback and trace", k, N)


def summary(orders, answers):
    scored = [
        {k: base.effects(seq, answers) for k, seq in run.items()} for run in orders
    ]
    a, b = scored
    joint = {k: tuple(u & v for u, v in zip(a[k], b[k], strict=True)) for k in MODES}

    def passed(group):
        return not group["standard"][1] - group["full"][1] and all(
            len(group["full"][0]) >= 12 + len(group[k][0])
            for k in ("center", "contrast", "swapped")
        )

    good = all(passed(group) for group in (a, b, joint))
    return {
        k: [
            *base.compare(joint, k),
            len(a[k][0]),
            len(b[k][0]),
            ("yes" if good else "no") if k == "full" else "—",
        ]
        for k in MODES
    }


def report():
    rows = []
    for k in layout.FILES:
        if marker(k).is_file():
            orders = checked(k, verify_trace=False)
            answers = [v for _, v in base.cases.checked()[: N * 2]]
            rows.extend(row(k, m, *v) for m, v in summary(orders, answers).items())
    if not rows:
        return []
    return [
        START
        + " [Compare the midpoint, contrast and full replacement](ACTIVATIONS.md#can-a-single-student-learn-the-change-and-the-shared-context) on the first twelve stations. Direction compares scores. Conflict and Equal require two correct opening tokens in both orders. A and B count conflicting pairs in the two orders separately. Changes refer to the unmodified student. These interventions require a second model.",
        "",
        "| Layout | Change | Direction | Conflict | Gained | Lost | Up | Equal | Gained | Lost | A | B | Pass |",
        "|---|---|" + "---:|" * 10 + "---|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    for k in layout.FILES:
        yield Work(
            "value-lesson-" + k,
            marker(k),
            (*cap.d.CMD[:-1], "dense_value_lesson.py", k),
            (layout.stage(k).marker("first"),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
