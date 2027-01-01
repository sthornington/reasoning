"""Fit single-prompt comparisons from matched changes. Check the repeated mean control."""

import sys
from pathlib import Path

import dense_three_margin_control as previous
import dense_three_quartet_math as model
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
fit = isolated(previous.first)
fit.ROOT = previous.first.ROOT / "quartets"
fit.model = model
fit.EDITS = model.EDITS
fit.METHODS = (fit.FULL, *fit.EDITS)
fit.ORDER = (fit.BASE, *fit.METHODS, fit.RESET)
_config = fit.config
_checked = fit.checked
_crossfit = fit.crossfit


def config(c):
    return {
        **_config(c),
        "driver": checksum(SCRIPT),
        "library": checksum(Path(model.parent.__file__)),
        "grouping": checksum(Path(model.probe.__file__)),
        "prior": read(previous.fit.marker(c))["digest"],
    }


def checked(c, file=None):
    doc = _checked(c, file)
    ref = previous.checked(c)
    if doc["files"][model.MEAN] != ref["files"][model.MEAN] or any(
        doc["scores"][a] != ref["scores"][a] for a in (fit.FULL, model.MEAN)
    ):
        raise ValueError("Mean control changed")
    by_edit = doc["quartets"]
    if set(by_edit) != set(fit.METHODS):
        raise ValueError("Missing diagnostic")
    for rows in by_edit.values():
        if set(rows) != set(fit.TASKS) or rows["total"] != [
            sum(row) for row in zip(*(rows[t] for t in fit.TASKS[1:]), strict=True)
        ]:
            raise ValueError("Unmatched tasks")
        for task, counts in rows.items():
            n = 384 if task == "total" else 96
            rises, ordered, hit, centered, gain, lost = counts
            if (
                not all(type(i) == int and 0 <= i <= 2 * n for i in counts)
                or ordered > n
                or rises < 2 * ordered
                or max(hit, centered) > ordered
                or hit + gain - lost != centered
                or lost > hit
                or hit + gain > ordered
            ):
                raise ValueError("Impossible quartet counts")
    return doc


def run(c):
    import numpy as np

    if fit.marker(c).exists():
        return checked(c)
    previous.checked(c)
    cfg = config(c)
    args, qs = fit.load(c)
    held, files, info = fit.crossfit(*args)
    if not np.array_equal(files[fit.FULL], fit.basis.matrix(c, fit.FULL)):
        raise ValueError("Starting comparison changed")
    fit.ROOT.mkdir(exist_ok=True, parents=True)
    prefix = fit.head(c, fit.FULL).read_bytes()[: -32 * fit.W]
    doc = {
        "files": {},
        "scores": fit.score(qs, args, held, files),
        "quartets": model.diagnose(held, args[4]),
    }
    for a in fit.EDITS:
        p = fit.head(c, a)
        p.write_bytes(prefix + files[a].T.tobytes())
        m = np.frombuffer(p.read_bytes()[-32 * fit.W :], "<f4").reshape(8, fit.W).T
        if not np.array_equal(m, files[a]):
            raise ValueError("Unstable serialization")
        doc["files"][a] = [
            checksum(p),
            *info[a],
            float(np.linalg.norm(m - files[fit.FULL])),
        ]
    if config(c) != cfg:
        raise ValueError("Input changed during training")
    fit.store.save(fit.marker(c), cfg, doc, lambda p: checked(c, p))
    for a, v in doc["scores"].items():
        print(c, a, v["total"], doc["quartets"][a]["total"], flush=True)
    return doc


fit.config, fit.checked, fit.run = config, checked, run
fit.crossfit = lambda *args: _crossfit(*args, arms=fit.EDITS)


def jobs():
    from campaign import Work

    for c in fit.CUTS:
        yield Work(
            "quartet-fit-" + c,
            fit.marker(c),
            ("flock", ".local/twin-fit.lock", "./run-block-cut", "--quartet-fit", c),
            (previous.fit.marker(c),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (cut,) = sys.argv[1:]
        run(cut)
