"""Check static interventions on another evidence year and separate reasoning panels."""

import asyncio
import math
import sys

import rule_compose_trial as trial
import season_trial as season
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

mix, g, c = trial.mix, trial.general, trial.c
PRIMARY = (mix.BOTH, "project", "quiet")
FILES = {"season": (*PRIMARY, "reflect", "louder"), **dict.fromkeys(g.PANELS, PRIMARY)}
ROOT = mix.ROOT / "transfer"


def marker(k, task):
    if k not in FILES.get(task, ()):
        raise ValueError("Unknown generalization panel")
    return ROOT / f"{task}-{k}.json"


def job(k, task):
    from campaign import Work

    target = marker(k, task)
    origin = trial.job(k, "tools")
    needs = [origin.marker, trial.marker(k, "logic")]
    if k != mix.BOTH:
        needs.append(marker(mix.BOTH, task))
    if task == "season":
        needs.append(season.marker("teacher"))
    else:
        needs.extend((marker(k, "season"), c.marker(g.RAW, task)))
    return Work(
        f"rule-tool-general-{task}-{k}",
        target,
        (*origin.command[:-3], "rule_tool_general.py", k, task),
        tuple(needs),
    )


def config(k, task):
    marker(k, task)
    sha = (
        mix.checked()["sha256"]
        if k == mix.BOTH
        else trial.STUDIES[k].checked()["files"][k]
    )
    if task == "season":
        cfg = season.config("teacher")
        return {
            "version": 1,
            "model": sha,
            "mode": "direct",
            "batch": c.g.e.pr.BATCH,
            "runtime": c.m.runtime.checked(),
            "seal": cfg["seal"],
            "budget": cfg["limit"],
        }
    return {**c.config(g.RAW, task), "model": sha, "role": "composition-" + k}


def categories(scores):
    result = {}
    for label, key, n in (
        ("Search", "minimal", 120),
        ("Read", "reading", 24),
        ("Paired search", "pairs", 60),
    ):
        left, right = [scores[k][key] for k in season.LABELS]
        if len(left | right) > n:
            raise ValueError("Mixed cases")
        for title, values in (
            ("Familiar", left),
            ("Reworded", right),
            ("Both", left & right),
        ):
            result[title + " " + label] = (n, values)
    return result


def checked(k, task):
    cfg = config(k, task)
    doc = read(marker(k, task))
    if task == "season":
        if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
            raise ValueError("Different year or file")
        doc = doc["data"]
        v = {key: doc[key] for key in season.LABELS}
        results = categories(season.scores(v, season.b.load()))
        elapsed = sum(item["seconds"] for item in v.values())
    else:
        scores = c.repeat.summary(doc, cfg, tasks=g.PANELS[task].panel())
        results = g.categories(task, scores)
        elapsed = scores["seconds"]
    if set(doc["buffers"]) != {"model", "KV", "compute"} or not all(
        math.isfinite(x) and x > 0 for x in (*doc["buffers"].values(), elapsed)
    ):
        raise ValueError("Bad measured costs")
    return results, (elapsed, sum(doc["buffers"].values()))


def run(k, task):
    out = marker(k, task)
    ROOT.mkdir(exist_ok=True)
    cfg = config(k, task)
    path = mix.OUTPUT if k == mix.BOTH else trial.STUDIES[k].path(k)
    if checksum(path) != cfg["model"]:
        raise ValueError("Unexpected inputs")
    if task == "season":
        e = c.g.e
        slots = cfg["batch"]
        log = out.with_suffix(".log")
        data = {}
        with (
            log.open("w") as stream,
            e.server(
                path,
                str(c.m.runtime.SERVER),
                slots=slots,
                log=stream,
                show_buffers=True,
                context_per_slot=e.pr.CONTEXT,
            ) as client,
        ):
            e.pr.check_template(client)
            for key in season.LABELS:
                student = e.Student(client, "direct", slots)
                rows = asyncio.run(season.evaluate(student, "direct", label=key))
                data[key] = {
                    "rows": rows,
                    "seconds": sum(call[-1] for call in student.engine.calls),
                }
        season.scores(data, season.b.load())
        data["buffers"] = e.buffers(log.read_text(errors="replace"))
        if checksum(path) != cfg["model"] or cfg != config(k, task):
            raise ValueError("Changed test")
        write(out, {"config": cfg, "data": data, "digest": digest(data)})
    else:
        ids = (
            c.fresh.validate(read(c.fresh.INPUTS))
            if task == "fresh"
            else c.repeat.cached()
        )
        c.live.run_plan(
            out,
            cfg,
            model_path=path,
            executable=c.m.runtime.SERVER,
            panel_inputs=(*g.PANELS[task].panel(), ids),
        )
        if checksum(path) != cfg["model"]:
            raise ValueError("Different deployment")
    results, _ = checked(k, task)
    print("Verified", task, k, {name: len(v[1]) for name, v in results.items()})


@mix.source_snapshot()
def report():
    rows, costs = [], []
    for task, files in FILES.items():
        if not marker(mix.BOTH, task).exists():
            continue
        raw = None
        if task == "season":
            teacher = categories(season.checked("teacher")[0]["teacher"])
        else:
            teacher = g.categories(task, g.teacher(task))
            raw = g.categories(task, c.checked(g.RAW, task)[0])
        for k in files:
            if not marker(k, task).exists():
                continue
            now, (secs, buffers) = checked(k, task)
            if k == mix.BOTH:
                reference = now
            if set(teacher) != set(now) or set(reference) != set(now):
                raise ValueError("Missing ability")
            for skill, target in teacher.items():
                oldloss = (
                    "–"
                    if raw is None
                    else len((raw[skill][1] & target[1]) - now[skill][1])
                )
                rows.append(
                    row(
                        task,
                        k,
                        skill,
                        *g.compare(target, reference[skill], now[skill]),
                        oldloss,
                    )
                )
            costs.append(row(task, k, f"{secs:.2f}", f"{buffers:,.2f}"))
    if not rows:
        return []
    return [
        "### Do the same files work on other records and games?",
        "",
        "The [transfer tests](ACTIVATIONS.md#do-the-output-changes-generalize-beyond-the-original-catalogs) compare complete searches and readings on another year of local evidence. Both requires the same success on both wordings. Paired search requires both directions of the inequality. These are 24-token trials. Fresh and Repeat are separate unaided reasoning panels with 768 tokens per question or move. They count correct pairs and complete game wins.",
        "",
        "Changes compare with Combined. Teacher gains and losses restrict those changes to teacher successes. Raw losses count the teacher successes solved by the unmodified cut and missed by this file, where available.",
        "",
        "| Panel | File | Ability | Cases | Combined | Current | Gains | Losses | Teacher | Kept | Missed | Teacher gains | Teacher losses | Raw losses |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "| Panel | File | Seconds excluding load | GPU buffers MiB |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]


if __name__ == "__main__":
    run(*sys.argv[1:])
