"""Replay identical long instructions before and after physical channel removal."""

import sys

import channel_slots as slots
import rule_quartet as q
from width_study import read

PANELS = {"Fourth": q, "Confirmation": q.previous}
VARIANTS = {f"{kind}{n}": (n, kind) for n in (24, 19) for kind in ("raw", "anchor")}
ROOT = q.r.ROOT / "width-controls"
live = q.r.live
BUDGET = q.s.LONG


def marker(panel, code):
    if panel not in PANELS or code not in VARIANTS:
        raise ValueError("Unknown width control")
    return ROOT / panel / (code + ".json")


def job(panel, code):
    from campaign import Work

    out = marker(panel, code)
    n, _ = VARIANTS[code]
    b = PANELS[panel]
    return Work(
        f"rule-width-{panel.lower()}-{code}",
        out,
        (*b.job(q.r.INTACT, BUDGET).command[:-3], "rule_width.py", panel, code),
        (b.INPUTS, slots.done(n)),
    )


def plan(panel, code):
    marker(panel, code)
    n, kind = VARIANTS[code]
    raw = kind == "raw"
    key = slots.SIZES[n] if raw else slots.key(n, "anchor")
    path = slots.base_path(n) if raw else slots.m.path(key)
    info = slots.checked(n)["files"][key]
    if (
        info["widths"] != [n * slots.BLOCK] * slots.m.COUNT
        or path.stat().st_size != info["bytes"]
    ):
        raise ValueError("Changed width or deployment size")
    cfg = q.s.plan(q.r.INTACT, BUDGET, PANELS[panel])
    cfg.update(
        role=key,
        model=info["sha256"],
        parameters=info["parameters"],
        bytes=info["bytes"],
        binary=live.checksum(live.BINS / "llama-server"),
        width_control=1,
    )
    return cfg, path


def checked(panel, code):
    data = read(marker(panel, code))
    cfg, _ = plan(panel, code)
    live.check_panel(data, cfg, PANELS[panel].questions(), [])
    return data


def run(panel, code):
    cfg, path = plan(panel, code)
    b = PANELS[panel]
    inputs = (b.questions(), [], b.verified(read(b.INPUTS))[BUDGET])
    live.verify_panel_inputs(cfg, inputs)
    out = marker(panel, code)
    out.parent.mkdir(parents=True, exist_ok=True)
    live.run_plan(out, cfg, model_path=path, panel_inputs=inputs)
    checked(panel, code)


if __name__ == "__main__":
    run(*sys.argv[1:])
