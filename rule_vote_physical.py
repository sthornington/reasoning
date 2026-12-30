"""Re-read each held question with both tied rows changed. No training here."""

import os

import rule_verdict_search as search
import rule_vote_edit as edit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

g, f, v = edit.g, edit.f, edit.v
PANELS = ("check", "reworded", "openings", "histories")
RELOAD = "vote-rollback"


def controls():
    return [
        i
        for i, r in enumerate(v.inputs())
        if r[0] != "select" and r[1] in v.CONTEXTS[2:]
    ]


def panels():
    by_name = {name: [r for r in g.inputs() if r[0] == name] for name in v.SPLITS[1:]}
    data = v.inputs()
    by_name.update(openings=[data[i] for i in controls()], histories=search.inputs())
    if [len(rows) for rows in by_name.values()] != [72, 72, 48, 152]:
        raise ValueError("Different cohort")
    return by_name


def marker(arm, panel):
    if arm not in edit.ARMS or panel not in PANELS:
        raise ValueError("Unknown panel")
    return edit.ROOT / (arm + "-" + panel + ".json")


def marker_trace(arm, panel):
    return v.ROOT / ("votes/" + marker(arm, panel).stem + ".bin")


def cfg(arm, panel, rows):
    return {
        "identity": g.validate_trace()["identity"],
        "arm": arm,
        "panel": panel,
        "fit": read(edit.DONE)["digest"],
        "rows": digest(rows),
    }


def checked(arm, panel):
    data = read(marker(arm, panel))
    rows = panels()[panel]
    path = marker_trace(arm, panel)
    if (
        data["config"] != cfg(arm, panel, rows)
        or path.stat().st_size != len(rows) * f.CAPTURE.size
        or data["trace"] != checksum(path)
    ):
        raise ValueError("Unverified physical response")
    scores = [x[-4:] for x in f.capture_rows(path, len(rows))]
    for s in scores:
        f.winner(s)
    return scores


def verify(arm):
    from memory_watch import GIB, available

    if available() < 28 * GIB or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Need CPU headroom")
    if checksum(edit.model(arm)) != read(edit.DONE)["data"]["files"][arm]["model"]:
        raise ValueError("Changed model")


def run(arm):
    verify(arm)
    edit.checked()
    search.checked(read(search.DONE))
    for name, rows in panels().items():
        done = marker(arm, name)
        if not done.is_file():
            verify(arm)
            settings = cfg(arm, name, rows)
            stamp = v.capture(edit.model(arm), "votes/" + done.stem, rows)
            verify(arm)
            if (
                cfg(arm, name, panels()[name]) != settings
                or f.identity() != settings["identity"]
            ):
                raise ValueError("Inputs changed")
            write(done, {"config": settings, "trace": stamp})
        checked(arm, name)
        print("Verified", arm, name, flush=True)
    rows = g.inputs()
    loc = (72, 73, 74, 75, 148, 149)
    label = "votes/" + arm + "-rollback"
    trace = v.capture(v.BASE, label, [rows[i] for i in loc])
    expected = f.capture_rows(g.TRACE, len(rows))
    if f.capture_rows(v.ROOT / (label + ".bin"), len(loc)) != [
        expected[i] for i in loc
    ]:
        raise ValueError("Parent mismatch")
    write(
        v.ROOT / (label + ".json"),
        {"trace": trace, "config": cfg(arm, "restore", rows)},
    )
    print("Parent reproduced", arm, flush=True)


if __name__ == "__main__":
    import sys

    for arm in sys.argv[1:]:
        run(arm)
