"""Hold activations fixed for the output intervention, without updating embeddings."""

import struct
import subprocess

import rule_vote_physical as phys
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

edit, g, f, v, s = phys.edit, phys.g, phys.f, phys.v, phys.search
DONE = edit.ROOT / "scores.json"
PANELS = {"grid": (g.TRACE, 216), "search": (s.TRACE, 152), "tools": (f.BASE, 144)}
ARMS = ("parent", *edit.ARMS)


def score(model, path, n):
    text = subprocess.check_output([edit.EXE, model, path], text=True)
    items = [
        list(struct.unpack("<4f", struct.pack("<4f", *map(float, line.split()))))
        for line in text.splitlines()
    ]
    if len(items) != n:
        raise ValueError("Incomplete score file")
    for a in items:
        f.winner(a)
    return items


def config():
    return {
        "fit": read(edit.DONE)["digest"],
        "config": edit.config(),
        "history": checksum(s.TRACE),
        "source": checksum(edit.SOURCE),
    }


def run():
    cfg = config()
    edit.checked()
    s.checked(read(s.DONE))
    f.checked()
    scores = {}
    for panel, (path, n) in PANELS.items():
        results = {}
        for k in ARMS:
            results[k] = score(v.BASE if k == "parent" else edit.model(k), path, n)
        scores[panel] = results
    if cfg != config():
        raise ValueError("Inputs changed")
    data = {"config": cfg, "scores": scores, "digest": digest(scores)}
    checked(data)
    write(DONE, data)
    print("Verified scores for all three panels", flush=True)


def checked(doc=None):
    doc = doc if doc is not None else read(DONE)
    scores = doc["scores"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(scores)
        or set(scores) != set(PANELS)
    ):
        raise ValueError("Changed readout")
    for panel, (path, n) in PANELS.items():
        results = scores[panel]
        parent = [x[-4:] for x in f.capture_rows(path, n)]
        if set(results) != set(ARMS):
            raise ValueError("Missing file")
        f.verify(results["parent"], parent)
        for rows in results.values():
            for a, b in zip(rows, parent, strict=True):
                f.winner(a)
                if list(a[2:]) != list(b[2:]):
                    raise ValueError("Changed competitor")
    return scores


def grid(rows):
    if len(rows) != 72:
        raise ValueError("Expected twelve stations")
    cases = [g.evidence(rows[i : i + 6]) for i in range(0, len(rows), 6)]
    return {label: {i for i, d in enumerate(cases) if d[label]} for label in cases[0]}


def answers(rows, actual):
    return {
        i
        for i, (x, r) in enumerate(zip(rows, actual, strict=True))
        if f.winner(x) == r[3]
    }


def pairs(rows):
    wins = answers(rows, s.inputs())
    return {j // 2 for j in range(0, len(rows), 2) if j in wins and j + 1 in wins}


def parts(score):
    result = {
        name: score["grid"][72 * i : 72 * (i + 1)] for i, name in enumerate(v.SPLITS)
    }
    result["openings"] = [score["tools"][i] for i in phys.controls()]
    result["histories"] = score["search"]
    return result


def summary():
    scores = checked()
    for arm in ARMS:
        panels = parts({k: val[arm] for k, val in scores.items()})
        print(
            arm,
            [
                [
                    len(grid(panels[k])[a])
                    for a in ("cross", "respond", "ordered", "four", "six")
                ]
                for k in v.SPLITS
            ],
            "pairs",
            len(pairs(panels["histories"])),
            "tools",
            len(answers(panels["openings"], phys.panels()["openings"])),
        )


if __name__ == "__main__":
    run()
    summary()
