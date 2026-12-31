"""Separate unwanted early changes from an incomplete fit after the changed digit."""

import subprocess
import sys
from pathlib import Path

import dense_value_trial as trial
from binding_portable import checksum
from followups import row
from width_study import read

lesson, fit = trial.lesson, trial.fit
base = lesson.base
c = base.c
CPP = Path("dense_value_scope.cpp")
MODES = ("wide", "standard", "prefix", "suffix", "whole", "donor", "mixed")
START = "**Does activating the edit on the instructions prevent the rescue?**"


def marker(k, label):
    if label not in ("first", "last"):
        raise ValueError("Unknown panel")
    return lesson.root(k) / ("scope-" + label + ".json")


def build(k):
    folder = lesson.root(k)
    code = (folder / "pair.inc").read_text()
    if code.count("cp.cb_eval=observe;") != 1:
        raise ValueError("Wrong callback")
    (folder / "paired.inc").write_text(code)
    (folder / "scope.cpp").write_bytes(CPP.read_bytes())
    base.baseline.runner.e.m.p.p.BUILD.build(folder / "scope.cpp", folder / "scope")


def setup(k, label):
    prev = lesson.layout.stage(k)
    panel, files = prev.setup(label)
    info = fit.verified(k)
    actual = read(trial.marker(k, fit.FULL))["config"]
    if (
        info["adapter"] != panel["files"][1][1]
        or panel["files"][1][0] != actual["model"]
        or info["files"][fit.FULL] != actual["adapter"]
        or checksum(lesson.root(k) / "paired.inc")
        != read(lesson.marker(k))["config"]["runner"]
    ):
        raise ValueError("Changed deployment")
    return {
        "code": checksum(Path(__file__)),
        "source": checksum(CPP),
        "exe": checksum(lesson.root(k) / "scope"),
        "study": panel,
        "reference": read(prev.marker(label))["digest"],
        "adapter": info["files"][fit.FULL],
        "lesson": read(lesson.marker(k))["digest"],
    }, (*files[:3], fit.path(k, fit.FULL))


def decode(rows, previous, live=None):
    if (
        len(previous) != lesson.N
        or len(rows) != lesson.N
        or (live is not None and len(live) != lesson.N)
    ):
        raise ValueError("Incomplete scope test")
    # Use the original score and vocabulary validation, renaming the seven arms.
    results = base.orientations([v + [0.0] for v in rows], lesson.N)
    for i, (x, ref) in enumerate(zip(rows, previous, strict=True)):
        for j, r in ((0, 0), (42, 36)):
            if x[j : j + 12] != ref[j : j + 12] or (
                live is not None and x[j + 30 : j + 36] != live[i][r + 24 : r + 30]
            ):
                raise ValueError("Changed donor, baseline or live intervention")
    return [
        {q: values[z] for q, z in zip(MODES, base.RULES, strict=True)}
        for values in results
    ]


def checked(k, label, path=None):
    cfg, _ = setup(k, label)
    raw = c.load(path or marker(k, label), cfg)
    previous = c.load(lesson.layout.stage(k).marker(label), cfg["study"])
    live = None
    if label == "first":
        data = read(lesson.marker(k))
        if data["digest"] != base.digest(data["data"]):
            raise ValueError("Changed interventions")
        live = data["data"]["rows"]
    return decode(raw, previous, live)


def run(k, label):
    dest = marker(k, label)
    if dest.is_file():
        return checked(k, label)
    trial.stage(k).checked(fit.FULL)
    lesson.checked(k, verify_trace=False)
    if label == "first":
        build(k)
    cfg, files = setup(k, label)
    rows = [[lesson.N, *cfg["study"]["base_parameters"]]]
    for v in base.prompts(label):
        rows.append(v[: 2 + 2 * v[0]])
    text = "".join(" ".join(map(str, v)) + "\n" for v in rows)
    logfile = dest.with_suffix(".log")
    with logfile.open("w") as err:
        proc = subprocess.run(
            [lesson.root(k) / "scope", *files],
            input=text,
            check=False,
            text=True,
            env=base.baseline.runner.e.m.p.env(),
            stdout=subprocess.PIPE,
            stderr=err,
        )
    log = logfile.read_text(errors="replace")
    if proc.returncode or log.count("offloaded 27/27 layers to GPU") != 2:
        raise ValueError("Scope test failed " + log[-420:])
    data = [list(map(float, v.split())) for v in proc.stdout.splitlines()]
    c.save(dest, cfg, data, lambda path: checked(k, label, path))
    print("Verified value scope and rollback", k, label, flush=True)


def summary(orders, answers):
    a, b = [{k: base.effects(v, answers) for k, v in order.items()} for order in orders]
    joint = {k: tuple(x & y for x, y in zip(a[k], b[k], strict=True)) for k in MODES}
    results = {}
    for k in MODES:
        other = {"suffix": "whole", "donor": "mixed"}.get(k)
        status = "—"
        gain = lost = "—"
        if other:
            ok = all(
                len(r[k][0]) >= 12 + len(r[other][0]) and not r[other][1] - r[k][1]
                for r in (a, b, joint)
            )
            status = "yes" if ok else "no"
            gain = len(joint[k][0]) - len(joint[other][0])
            lost = len(joint[other][1] - joint[k][1])
        results[k] = [
            len(joint[k][2]),
            len(joint[k][0]),
            len(a[k][0]),
            len(b[k][0]),
            len(joint[k][1]),
            gain,
            lost,
            status,
        ]
    return results


def report():
    rows = []
    for label in base.PANELS[1:]:
        for k in lesson.layout.FILES:
            if not marker(k, label).is_file():
                continue
            gold = [v for _, v in base.cases.checked()]
            ans = [gold[j] for i in base.selected(label) for j in (i, i + 1)]
            scores = summary(checked(k, label), ans)
            rows.extend(row(label, k, m, *v) for m, v in scores.items())
    if not rows:
        return []
    return [
        START
        + " [Switch the learned update independently on either side of the changed digit](ACTIVATIONS.md#did-the-learned-edit-change-too-much-of-the-prompt). Prefix and suffix use the learned edit in only one region. Whole uses it everywhere. Donor uses Wide values only from the digit onward. Mixed adds the prefix edit to Donor. Gain and Lost count the net conflict gain and individual same-answer losses on removing the prefix edit. A and B are the two orders.",
        "",
        "| Set | Layout | Change | Direction | Conflict | A | B | Equal | Gain | Lost | Pass |",
        "|---|---|---|" + "---:|" * 7 + "---|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    for label in base.PANELS[1:]:
        for k in lesson.layout.FILES:
            needs = [
                trial.marker(k, fit.FULL),
                lesson.marker(k),
                lesson.layout.stage(k).marker(label),
            ]
            if label == "last":
                needs.append(marker(k, "first"))
            yield Work(
                "value-scope-" + k + "-" + label,
                marker(k, label),
                (*lesson.cap.d.CMD[:-1], "dense_value_scope.py", k, label),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1], sys.argv[2])
