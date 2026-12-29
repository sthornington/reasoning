"""Check for unaided regressions after a change to tool choice."""

import math
import sys

import rule_card_live as live
import rule_restore_choice as choice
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


GUARD = ("guard-match", "guard-plain")
RERUN = "intact-rerun"
REPAIRS = (
    *live.restore.fit.ARMS,
    *live.pair.LIVE,
    *(k for k in live.PARTIAL if not k.endswith("-reverse")),
)


CENTERED = {k + "-" + mode: (k, mode) for k in choice.ARMS for mode in choice.MODES}


def source(k):
    return CENTERED[k][0] if k in CENTERED else live.base(k)


def adapter(k):
    if k == RERUN:
        return None
    if k in CENTERED:
        return choice.path(*CENTERED[k])
    return live.provider(k).path(k)


def rollback(k):
    if k in live.pair.LIVE:
        return live.base(k) + "-clear"
    return live.base(k) + ("-reset" if k in live.PARTIAL else "-back")


def marker(k):
    if k not in (*ARMS, *GRID, *INTACT, *FOLLOW, *GUARD, RERUN, *REPAIRS, *CENTERED):
        raise ValueError("Unexpected final-block comparison")
    return w.ROOT / (k + "-fresh.json")


def job(k):
    from campaign import Work

    baseline = t.job(source(k) if k in REPAIRS or k in CENTERED else w.BASE, "fresh")
    if k in CENTERED:
        return Work(
            "rule-card-fresh-" + k,
            marker(k),
            (*baseline.command[:-3], "rule_card_fresh.py", k),
            (baseline.marker, choice.marker(source(k)), choice.marker(source(k), True)),
        )
    if k == RERUN:
        return Work(
            "rule-card-fresh-" + k,
            marker(k),
            (*baseline.command[:-3], "rule_card_fresh.py", k),
            (marker("intact-plain"), c.fresh.marker(t.j.wide.MODEL)),
        )
    restored = "grid-restored" if k in GRID else "late-restored"
    if k in REPAIRS:
        restored = rollback(k)
    elif k in GUARD:
        restored = "guard-restored"
    elif k in FOLLOW:
        restored = "follow-restored"
    elif k in INTACT:
        restored = "intact-restored"
    return Work(
        "rule-card-fresh-" + k,
        marker(k),
        (*baseline.command[:-3], "rule_card_fresh.py", k),
        (
            c.fresh.marker(t.j.wide.MODEL)
            if k in (*INTACT, *FOLLOW, *GUARD)
            else baseline.marker,
            live.marker(restored, "direct"),
            live.marker(restored, "year"),
            live.manifest(k),
        ),
    )


def config(k):
    marker(k)
    parent = source(k) if k in REPAIRS or k in CENTERED else w.BASE
    cfg = t.config(parent, "fresh", w.trace.inventory(parent))
    if k in CENTERED:
        original, mode = CENTERED[k]
        meta = choice.adapters(original)[mode]
        return {**cfg, "adapter": meta["sha256"], "role": "card-" + k}
    if live.base(k) == "repeat":
        meta = w.trace.inventory("repeat")["repeat"]
        cfg = {**cfg, "model": meta["sha256"], "widths": [t.fit.WIDTH] * 26}
        if read(c.fresh.marker(t.j.wide.MODEL))["plan"]["model"] != cfg["model"]:
            raise ValueError("Wrong intact reference")
    if k == RERUN:
        return {**cfg, "role": "card-" + k}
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
    if k in CENTERED:
        choice.checked(source(k))
    if k in REPAIRS:
        for panel in live.PANELS:
            live.checked(rollback(k), panel)
    cfg = config(k)
    model = t.study(source(k)).path(source(k))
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
        adapter=adapter(k),
        panel_inputs=(*c.fresh.panel(), tokens),
    )
    if checksum(model) != cfg["model"] or cfg != config(k):
        raise ValueError("Different deployment")
    checked(k, tmp)
    tmp.replace(dest)
    print("Verified unaided comparison", k)


def agreement(previous, current, key):
    left, right = previous[key], current[key]
    uids = [case["uid"] for case in left]
    if len(set(uids)) != len(uids) or uids != [case["uid"] for case in right]:
        raise ValueError("Unmatched reference cases")
    same = sum(a == b for a, b in zip(left, right, strict=True))
    return f"{same} of {len(left)}"


def report():
    import rule_joint_report as r

    files = [k for k in (*ARMS, *GRID, *INTACT, *FOLLOW, *GUARD) if marker(k).exists()]
    if not files:
        return []
    teacher = r.categories("fresh", t.b.teacher("fresh"))
    raw = t.checked(w.BASE, "fresh", w.trace.inventory(w.BASE))[0]
    base = r.categories("fresh", raw)
    lines = []
    costs = []
    comparison = []
    if any(k in (*INTACT, *FOLLOW, *GUARD) for k in files):
        files.insert(
            next(i for i, k in enumerate(files) if k in (*INTACT, *FOLLOW, *GUARD)),
            "intact",
        )
    for k in ("base", *files):
        if k == "intact":
            raw = t.original("fresh")[0]
            if marker(RERUN).exists():
                raw = checked(RERUN)
                previous = read(c.fresh.marker(t.j.wide.MODEL))
                current = read(marker(RERUN))
                comparison = [
                    f"The intact reference here repeats the unedited student with the loader used for the adapters. Against the earlier stock run, {agreement(previous, current, 'rows')} answer records and {agreement(previous, current, 'games')} game records matched exactly. Answer records include completion status, length, prediction and correctness.",
                    "",
                ]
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
        *comparison,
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
