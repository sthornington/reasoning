"""Check the same wider weights with the search adapter off, on, then off."""

import dense_recover_trial as v
from binding_portable import checksum
from followups import row
from width_study import read

p, c, t, h = v.p, v.c, v.t, v.h
ROOT = p.ROOT / "rollback"
DONE = ROOT / "wide.json"


def verify_config(off, on):
    additions = {"adapter", "driver", "experiment", "widths", "trial"}
    shared = set(off) - {"role"}
    if (
        off.get("adapter") is not None
        or not on.get("adapter")
        or off.get("budget") != 768
        or not {
            "inputs",
            "model",
            "runtime",
            "mode",
            "controller",
            "registration",
            "batch",
        }
        <= shared
        or any(on.get(k) != off[k] for k in shared)
        or set(on) - set(off) != additions
        or on.get("trial") != v.THINK
    ):
        raise ValueError("Conditions differ beyond adapter and run metadata")


def compare(panel):
    verify_config(h.config(c.PARENT, panel), v.config(p.BASE, v.THINK, panel))
    return (
        h.checked(c.PARENT, panel),
        v.checked(p.BASE, v.THINK, inputs=panel),
        h.checked(h.TEACHER, panel),
    )


def checked(panel=None, file=None):
    panel = panel or h.dataset()
    off, _, _ = compare(panel)
    replay = h.checked(c.PARENT, panel, file or DONE)
    if replay != off or t.replay(read(file or DONE), "reserve") != t.replay(
        read(h.marker(c.PARENT)), "reserve"
    ):
        raise ValueError("Off replay differed")
    return replay


def run():
    if DONE.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    panel = h.dataset()
    compare(panel)
    cfg = h.config(c.PARENT, panel)
    c.verify_source()
    if checksum(c.BASE) != cfg["model"]:
        raise ValueError("Changed source")
    tmp = DONE.with_suffix(".pending.json")
    h.live.run_plan(
        tmp,
        cfg,
        model_path=c.BASE,
        executable=t.search.c.m.runtime.SERVER,
        panel_inputs=panel[0],
    )
    c.verify_source()
    out = checked(panel, tmp)
    tmp.replace(DONE)
    print("Verified off replay", {k: len(v) for k, v in out.items()}, flush=True)


def job():
    from campaign import Work

    return Work(
        "wider-adapter-rollback",
        DONE,
        (*c.d.job().command[:-2], "dense_rollback.py"),
        (v.marker(p.BASE, v.THINK), h.marker(c.PARENT)),
    )


def report():
    if not v.marker(p.BASE, v.THINK).exists():
        return []
    panel = h.dataset()
    off, on, teacher = compare(panel)
    rows = []
    for task in ("unaided", *h.UNAIDED, "evidence", "games"):
        a, b, y = off[task], on[task], teacher[task]
        rows.append(
            row(
                task,
                len(y),
                len(a),
                len(b),
                len(b - a),
                len(a - b),
                len(y - a),
                len(y - b),
            )
        )
    verdict = (
        "Reopening the original file reproduced every recorded answer, length and game action."
        if DONE.exists() and checked(panel)
        else "The replay after disabling the adapter is pending."
    )
    return [
        "### What did keeping the search adapter active cost?",
        "",
        "The [same wider file](ACTIVATIONS.md#does-the-active-search-adapter-account-for-the-reasoning-loss) runs the same two draws with and without its search adapter. The base checksum, controller, prompt identifiers, batch and runtime agree. The 120B teacher and students have 768 tokens per turn. Unaided covers 96 pairs. Each skill has 16 pairs. Both answers must be correct. There are 24 interactive games.",
        "",
        "Gained and Lost track changes from Off to On. Missed counts teacher successes lost by each version. "
        + verdict,
        "",
        "| Task | Teacher | Off | On | Gained | Lost | Missed off | Missed on |",
        "|---|" + "---:|" * 7,
        *rows,
        "",
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
