"""Generate complete replies and play through the reduced checkpoints."""

import math
import subprocess
import sys
import time

import rule_depth_fit as fit
import rule_depth_mix as mix
import rule_depth_pair as pair
import rule_energy_trial as e
import rule_gaps_fit as distributed
import rule_tool_general as broad
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r = e.g.r
c = broad.c
ROOT = fit.ROOT
TASKS = ("short", "tools", "fresh")
ALL = (*fit.ARMS, *pair.ARMS)


def study(arm):
    if arm in distributed.ARMS:
        return distributed
    if arm in mix.ARMS:
        return mix
    if arm in pair.ARMS:
        return pair
    if arm in fit.ARMS:
        return fit
    raise ValueError("Unknown depth study")


def marker(arm, task):
    fit.path(arm)
    if task not in TASKS:
        raise ValueError("Unknown task")
    suffix = "-fixed" if task == "short" and arm in distributed.ARMS else ""
    return ROOT / f"{task}-{arm}{suffix}.json"


def job(arm, task):
    from campaign import Work

    prior = {
        "short": e.job,
        "tools": lambda: broad.trial.job("project", "tools"),
        "fresh": lambda: broad.job("project", "fresh"),
    }[task]()
    return Work(
        f"rule-depth-{task}-{arm}",
        marker(arm, task),
        (*prior.command[:5], "rule_depth_trial.py", arm, task),
        (study(arm).DONE, prior.marker),
    )


def sources(bounds, fixed=False):
    original = e.sources(bounds)
    text = "\n".join(original)
    edits = {
        "2386197504ULL": str(fit.PARAMETERS) + "ULL",
        "blk.25.ffn_up.weight": "blk.15.ffn_up.weight",
        **{k + "-25": k + "-15" for k in ("ffn_norm", "ffn_gate", "ffn_up")},
    }
    if fit.t.DROP != 10 or any(
        text.count(k) != (2 if k.endswith("ULL") else 1) for k in edits
    ):
        raise ValueError("Changed final layer")

    def retarget(s):
        for key, value in edits.items():
            s = s.replace(key, value)
        return s

    result = tuple(retarget(s) for s in original)
    if not fixed:
        return result
    # A different stop time in a neighboring reply must not resize the decode
    # batch when we compare conditional output to an individual adapter mode.
    short, long, main = result
    replacements = {
        "if(t>=v.remaining() || (t && result[i].back()==2)) continue;": 'require(v.remaining()==Budget,"Expected short answers"); if(t>=Budget) continue;',
        "result[active[j]].push_back(next[j]);": "if(!t || result[active[j]].back()!=2) result[active[j]].push_back(next[j]);",
    }
    for old, new in replacements.items():
        if long.count(old) != 1:
            raise ValueError("Changed answer loop")
        long = long.replace(old, new)
    return short, long, main


def build(bounds, fixed=False):
    for name, source in zip(
        ("timed_rows.cpp", "timed_deliberation.cpp", "short.cpp"),
        sources(bounds, fixed),
        strict=True,
    ):
        (ROOT / name).write_text(source)
    r.test.t.build(ROOT / "short.cpp", ROOT / "trial")


def config(arm, task, files):
    marker(arm, task)
    sha = files[arm]["sha256"]
    if task == "short":
        before, examples = e.config()
        if read(e.DONE)["config"] != before:
            raise ValueError("Changed control")
        return {
            **before,
            "model": sha,
            "source": digest(sources(before["bounds"], arm in distributed.ARMS)),
            **({"fixed": True} if arm in distributed.ARMS else {}),
        }, examples
    if task == "tools":
        cfg, _ = broad.trial.config("project", "tools")
    else:
        cfg = broad.config("project", task)
    if len(cfg["widths"]) != 26 or cfg["model"] != read(fit.DONE)["config"]["source"]:
        raise ValueError("Changed original")
    return {
        **cfg,
        "model": sha,
        "role": "depth-" + arm,
        "widths": [fit.t.WIDTH] * (26 - fit.t.DROP),
    }, None


def switches(data, baseline):
    e.g.validate(data, baseline, e.ARMS)
    scores, chosen = data["scores"], data["chosen"]
    if set(chosen) != set(baseline):
        raise ValueError("Incomplete decisions")
    for label, bits in chosen.items():
        if set(bits) - {0, 1} or scores["conditional"][label] != [
            left if bit else right
            for left, right, bit in zip(
                scores["adapter"][label], scores["base"][label], bits, strict=True
            )
        ]:
            raise ValueError("Mismatched switching")


def checked(arm, task, files, out=None):
    cfg, _ = config(arm, task, files)
    doc = read(marker(arm, task) if out is None else out)
    if task == "fresh":
        scores = c.repeat.summary(doc, cfg, tasks=broad.g.PANELS[task].panel())
        sets = broad.g.categories(task, scores)
        elapsed = scores["seconds"]
        data = doc
    else:
        data = doc["data"]
        if cfg != doc["config"] or digest(data) != doc["digest"]:
            raise ValueError("Changed run")
        if task == "short":
            switches(data, read(e.DONE)["data"]["scores"]["base"])
            return data
        sets = broad.g.categories("direct", c.score(data, cfg))
        elapsed = sum(data[k]["seconds"] for k in ("first", "second"))
    buffers = data["buffers"]
    if set(buffers) != {"model", "KV", "compute"} or not all(
        0 < v < math.inf for v in (*buffers.values(), elapsed)
    ):
        raise ValueError("Invalid runtime")
    return sets, (elapsed, sum(buffers.values()))


def immediate(path, cfg, examples, out):
    build(cfg["bounds"], cfg.get("fixed", False))
    log = out.with_suffix(".log")
    with log.open("wb") as fp:
        start = time.monotonic()
        proc = subprocess.run(
            [
                str(ROOT / "trial"),
                str(path),
                "/dev/null",
                str(e.fit.p.PATH),
                "/dev/null",
            ],
            input=r.payload(cfg, examples),
            stdout=subprocess.PIPE,
            stderr=fp,
            check=True,
        )
        elapsed = time.monotonic() - start
    data = e.parse(proc.stdout.decode("ascii"), examples)
    data.update(
        seconds=elapsed,
        buffers=r.test.d.budgets(
            log.read_text(errors="replace"), r.test.d.t.m.BASE, adapter=False
        ),
    )
    switches(data, read(e.DONE)["data"]["scores"]["base"])
    write(out, {"config": cfg, "data": data, "digest": digest(data)})


def run(arm, task):
    with r.trial.mix.source_snapshot():
        files = study(arm).checked()["files"]
        cfg, examples = config(arm, task, files)
        path = fit.path(arm)
        target = marker(arm, task)
        out = target.with_name(target.stem + ".partial.json")
        if checksum(path) != cfg["model"]:
            raise ValueError("Wrong model")
        if task == "short":
            immediate(path, cfg, examples, out)
        elif task == "tools":
            c.tools(arm, "direct", cfg, output=out, model_path=path)
        else:
            inputs = c.fresh.validate(read(c.fresh.INPUTS))
            c.live.run_plan(
                out,
                cfg,
                model_path=path,
                executable=c.m.runtime.SERVER,
                panel_inputs=(*broad.g.PANELS[task].panel(), inputs),
            )
        if checksum(path) != cfg["model"]:
            raise ValueError("Changed trial")
        # checked rebuilds the plan from its sources and compares it to the staged file.
        checked(arm, task, files, out)
        out.replace(target)
        print("Verified", arm, task)


if __name__ == "__main__":
    run(*sys.argv[1:])
