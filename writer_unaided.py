"""Check if tool-guided swaps lose previously retained reasoning or game successes."""

import argparse

import work_repeat as r
import writer_host as h
from followups import row
from width_study import read

ARMS = {"scan": "Larger student", "depth": "Depth control"}
NEW = h.q.models(h.N)[0]
OLD = h.m.lift.DONOR
REFS = {"teacher": "120B", OLD: "Earlier", NEW: "Newer"}
PANELS = {"main": r.z, "repeat": r}


def marker(arm, panel):
    if panel not in PANELS or arm not in ARMS:
        raise ValueError("Unregistered deployment")
    return h.ROOT / f"unaided-{arm}-{panel}.json"


def spec(arm, panel):
    marker(arm, panel)
    cfg = h.config()
    model = h.verify(read(h.DONE), cfg)[arm]["model"]
    base = PANELS[panel].spec(NEW)
    if "adapter" in base or base["model"] != cfg["endpoint"]["mapping"]["base"]:
        raise ValueError("Unexpected adapter or deployment")
    return {**base, "role": "host-" + arm, "model": model}


def summary(data, cfg, panel):
    if panel == "repeat":
        return r.summary(data, cfg)
    hits, pairs, groups = r.live.check(data, cfg)
    wins = {k for k, v in pairs.items() if v}
    if set(groups) != set(r.DOMAINS) or any(len(v) != 16 for v in groups.values()):
        raise ValueError("Missing main cases")
    return {
        "answers": sum(hits.values()),
        "pairs": wins,
        "wins": {g["uid"] for g in data["games"] if g["correct"]},
        "groups": {k: wins & set(v) for k, v in groups.items()},
        "tokens": sum(v["length"] for v in data["rows"]),
        "seconds": sum(t for t, _ in data["calls"]),
        "buffers": sum(data["buffers"].values()),
    }


def checked(arm, panel):
    if arm in REFS:
        bench = PANELS[panel]
        return summary(read(bench.marker(arm)), bench.spec(arm), panel)
    return summary(read(marker(arm, panel)), spec(arm, panel), panel)


def run(arm, panel):
    base = h.files(arm)[0]
    cfg = spec(arm, panel)
    args = {} if panel == "main" else {"panel_inputs": (*r.panel(), r.cached())}
    r.live.run_plan(marker(arm, panel), cfg, model_path=base, **args)
    if h.checksum(base) != cfg["model"]:
        raise ValueError("Changed standalone weights")
    checked(arm, panel)


def jobs():
    from campaign import Work

    for panel, bench in PANELS.items():
        for arm in ARMS:
            extra = () if panel == "main" else (r.INPUTS, marker(arm, "main"))
            yield Work(
                f"writer-unaided-{arm}-{panel}",
                marker(arm, panel),
                (
                    "flock",
                    ".local/gpu.lock",
                    "python3",
                    "-u",
                    "memory_watch.py",
                    "writer_unaided.py",
                    arm,
                    panel,
                ),
                (h.DONE, *(bench.marker(k) for k in REFS), *extra),
            )


def compare(ref, new, trial):
    return (
        len(ref),
        len(trial),
        len(trial & ref),
        len(ref - trial),
        len((trial & ref) - new),
        len((new & ref) - trial),
    )


def unpack(s):
    return {"All pairs": s["pairs"], **s["groups"], "Games": s["wins"]}


def report():
    table = []
    cat = []
    for panel in PANELS:
        complete = [k for k in ARMS if marker(k, panel).exists()]
        if not complete:
            continue
        scores = {k: checked(k, panel) for k in (*REFS, *complete)}
        teacher, new = (unpack(scores[k]) for k in ("teacher", NEW))
        for key, item in scores.items():
            if key == "teacher":
                continue
            title = {**REFS, **ARMS}[key]
            tag = panel.capitalize()
            table.append(
                row(
                    tag,
                    title,
                    item["answers"],
                    len(item["pairs"]),
                    len(item["wins"]),
                    f"{item['tokens']:,}",
                    f"{item['buffers']:,.1f}",
                    f"{item['seconds']:.1f}",
                )
            )
            for skill, solved in unpack(item).items():
                cat.append(
                    row(tag, title, skill, *compare(teacher[skill], new[skill], solved))
                )
    if not table:
        return []
    return [
        "### Does restoring nine blocks preserve unaided reasoning?",
        "",
        f"We [deployed both substitutions](ACTIVATIONS.md#does-restoring-nine-blocks-preserve-unaided-reasoning) without a tool adapter. The two endpoint cuts and the mixtures each occupy {h.config()['bytes']:,} bytes. Tokens count response generation for the question pairs. Seconds include games. MiB sums the reported runtime buffers.",
        "",
        "| Panel | File | Answers | Pairs | Games | Tokens | MiB | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "Kept and missed count the 120B teacher's successes. Gains and losses compare those same successes with the newer cut. Every loss matters even if the total score rose.",
        "",
        "| Panel | File | Skill | Teacher | Student | Kept | Missed | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *cat,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("panel", choices=PANELS)
    args = cli.parse_args()
    run(args.arm, args.panel)
