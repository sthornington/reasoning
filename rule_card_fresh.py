"""Check for unaided regressions after a change to tool choice."""

import math
import sys

import rule_card_live as live
from binding_portable import checksum
from followups import row
from width_study import read

w = live.w
t = live.t
c = live.c
ARMS = ("late-write4", "late-permuted4", "late-constant4", "late-write8")


GRID = ("grid-match", "grid-plain", "grid-lift", "grid-sign")
INTACT = tuple(k.replace("grid-", "intact-") for k in GRID)


FOLLOW = ("follow-match", "follow-stop", "follow-sign")


def marker(k):
    if k not in (*ARMS, *GRID, *INTACT, *FOLLOW):
        raise ValueError("Unexpected final-block comparison")
    return w.ROOT / (k + "-fresh.json")


def job(k):
    from campaign import Work

    baseline = t.job(w.BASE, "fresh")
    restored = "grid-restored" if k in GRID else "late-restored"
    if k in FOLLOW:
        restored = "follow-restored"
    elif k in INTACT:
        restored = "intact-restored"
    return Work(
        "rule-card-fresh-" + k,
        marker(k),
        (*baseline.command[:-3], "rule_card_fresh.py", k),
        (
            c.fresh.marker(t.j.wide.MODEL)
            if k in (*INTACT, *FOLLOW)
            else baseline.marker,
            live.marker(restored, "direct"),
            live.marker(restored, "year"),
            live.manifest(k),
        ),
    )


def config(k):
    marker(k)
    cfg = t.config(w.BASE, "fresh", w.trace.inventory(w.BASE))
    if k in (*INTACT, *FOLLOW):
        meta = w.trace.inventory("repeat")["repeat"]
        cfg = {**cfg, "model": meta["sha256"], "widths": [t.fit.WIDTH] * 26}
        if read(c.fresh.marker(t.j.wide.MODEL))["plan"]["model"] != cfg["model"]:
            raise ValueError("Wrong intact reference")
    return {
        **cfg,
        "adapter": live.provider(k).checked(k)[k]["sha256"],
        "role": "card-" + k,
    }


def checked(k, path=None):
    cfg = config(k)
    data = read(path or marker(k))
    results = c.repeat.summary(data, cfg, tasks=c.fresh.panel())
    if not all(
        0 < x < math.inf for x in (results["seconds"], *data["buffers"].values())
    ):
        raise ValueError("Incomplete cost")
    t.b.categories("fresh", results)
    return results


def run(k):
    cfg = config(k)
    model = t.study(live.base(k)).path(live.base(k))
    if checksum(model) != cfg["model"]:
        raise ValueError("Changed model")
    dest = marker(k)
    tmp = dest.with_suffix(".partial.json")
    tokens = c.fresh.validate(read(c.fresh.INPUTS))
    c.live.run_plan(
        tmp,
        cfg,
        model_path=model,
        executable=c.m.runtime.SERVER,
        adapter=live.provider(k).path(k),
        panel_inputs=(*c.fresh.panel(), tokens),
    )
    if checksum(model) != cfg["model"] or cfg != config(k):
        raise ValueError("Different deployment")
    checked(k, tmp)
    tmp.replace(dest)
    print("Verified unaided comparison", k)


def report():
    import rule_joint_report as r

    files = [k for k in (*ARMS, *GRID, *INTACT, *FOLLOW) if marker(k).exists()]
    if not files:
        return []
    teacher = r.categories("fresh", t.b.teacher("fresh"))
    raw = t.checked(w.BASE, "fresh", w.trace.inventory(w.BASE))[0]
    base = r.categories("fresh", raw)
    lines = []
    costs = []
    if any(k in (*INTACT, *FOLLOW) for k in files):
        files.insert(
            next(i for i, k in enumerate(files) if k in (*INTACT, *FOLLOW)), "intact"
        )
    for k in ("base", *files):
        if k == "intact":
            raw = t.original("fresh")[0]
            base = r.categories("fresh", raw)
        scores = raw if k in ("base", "intact") else checked(k)
        observed = r.categories("fresh", scores)
        costs.append(row(k, f"{scores['seconds']:.2f}", f"{scores['buffers']:,.2f}"))
        for domain, (count, done) in observed.items():
            target = teacher[domain][1]
            before = base[domain][1]
            lines.append(
                row(
                    k,
                    domain,
                    count,
                    len(done),
                    len(done - before),
                    len(before - done),
                    len(target),
                    len(done & target),
                    len(target - done),
                    len((before - done) & target),
                )
            )
    return [
        "### Did the final-block edits also preserve reasoning and play?",
        "",
        "The [unaided comparison](ACTIVATIONS.md#does-the-final-block-tool-edit-leave-reasoning-and-games-intact) allows 768 tokens per turn. Base is the unchanged four-cut file. Intact rows use the original 26-block student as the reference. Other gains and losses refer to base. Kept and missed split teacher successes. Shared losses are problems both the reference and the teacher solved that this file missed.",
        "",
        "| File | Skill | Cases | Solved | Gains | Losses | Teacher | Kept | Missed | Shared losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "| File | Inference seconds | Allocated MiB |",
        "|---|---:|---:|",
        *costs,
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
