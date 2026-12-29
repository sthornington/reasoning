"""Measure full actions, reasoning and play after physical depth changes."""

import math
import sys

import rule_band_fit as bands
import rule_bridge_general as b
import rule_chain_fit as chain
import rule_chain_mix as crossed
import rule_eleven as eleven
import rule_gap_factor as factor
import rule_joint_fit as fit
import rule_joint_isolate as isolate
import rule_joint_parts as parts
import rule_keep14 as protect
import rule_sequence_cross as requests
import rule_sequence_files as sequence
import rule_sequence_larger as larger
import rule_span_cross as cube
import rule_span_files as span
import rule_substeps as steps
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c = b.c
j = fit.j
ROOT = fit.ROOT
TASKS = ("direct", "fresh")


def study(arm):
    if arm in larger.ARMS:
        return larger
    if arm in requests.ARMS:
        return requests
    if arm in sequence.ARMS:
        return sequence
    if arm in steps.ARMS:
        return steps
    if arm in eleven.ARMS:
        return eleven
    if arm in cube.ARMS:
        return cube
    if arm in span.ARMS:
        return span
    if arm in factor.ARMS:
        return factor
    if arm in bands.ARMS:
        return bands
    if arm in crossed.ARMS:
        return crossed
    if arm in chain.ARMS:
        return chain
    if arm in protect.ARMS:
        return protect
    if arm in fit.ARMS:
        return fit
    if arm in parts.ARMS:
        return parts
    if arm in isolate.ARMS:
        return isolate
    raise ValueError("Unknown study")


def marker(arm, task):
    if task not in TASKS or (study(arm) in (isolate, parts) and task != "direct"):
        raise ValueError("Unexpected deployment")
    return ROOT / f"{arm}-{task}.json"


def job(arm, task):
    from campaign import Work

    origin = b.job("matched", task)
    fit_marker = chain.marker(chain.ARMS[arm]) if arm in chain.ARMS else study(arm).DONE
    if arm in larger.ARMS:
        fit_marker = larger.TEST
    if arm in requests.ARMS:
        fit_marker = requests.TEST
    if arm in sequence.ARMS:
        fit_marker = sequence.TEST
    if arm in steps.ARMS:
        fit_marker = steps.TEST
    if arm in span.ARMS:
        fit_marker = span.TEST
    if arm in cube.ARMS:
        fit_marker = cube.TEST
    return Work(
        f"rule-joint-{task}-{arm}",
        marker(arm, task),
        (*origin.command[:-3], "rule_joint_trial.py", arm, task),
        (fit_marker, c.marker(b.RAW, task)),
    )


def config(arm, task, files):
    marker(arm, task)
    old = c.config(b.RAW, task)
    return {
        **old,
        "model": files[arm]["sha256"],
        "role": "joint-depth-" + arm,
        "widths": [fit.WIDTH] * (26 - study(arm).ARMS[arm]),
    }


def original(task):
    name = j.wide.MODEL
    parent = read(j.DONE)["config"]["source"]
    if task == "direct":
        first, second = c.g.t, c.g
        if (
            read(first.marker(name, task))["spec"]["model"] != parent
            or read(second.marker(name, task))["config"]["model"] != parent
        ):
            raise ValueError("Unexpected intact reference")
        a, u = first.checked(name, task, keep_reading=True)
        z, v = second.checked(name, task)
        if u["buffers"] != v["buffers"]:
            raise ValueError("Different intact allocation")
        return {"first": a, "second": z}, (u["seconds"] + v["seconds"], u["buffers"])
    doc = read(c.fresh.marker(name))
    if doc["plan"]["model"] != parent:
        raise ValueError("Different benchmark file")
    result = c.fresh.checked(name)
    return result, (result["seconds"], doc["buffers"])


def checked(arm, task, files, file=None):
    cfg = config(arm, task, files)
    doc = read(marker(arm, task) if file is None else file)
    if task == "direct":
        if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
            raise ValueError("Bad tool record")
        doc = doc["data"]
        scores = c.score(doc, cfg)
        elapsed = sum(doc[k]["seconds"] for k in ("first", "second"))
    else:
        scores = c.repeat.summary(doc, cfg, tasks=c.fresh.panel())
        elapsed = scores["seconds"]
    buffers = doc["buffers"]
    if set(buffers) != {"model", "KV", "compute"} or not all(
        0 < x < math.inf for x in (elapsed, *buffers.values())
    ):
        raise ValueError("Invalid runtime")
    b.categories(task, scores)
    return scores, (elapsed, buffers)


def run(arm, task):
    path = study(arm).path(arm)
    files = study(arm).checked(arm)
    cfg = config(arm, task, files)
    dest = marker(arm, task)
    tmp = dest.with_suffix(".partial.json")
    if task == "direct":
        c.tools(arm, task, cfg, output=tmp, model_path=path)
    else:
        tokens = c.fresh.validate(read(c.fresh.INPUTS))
        c.live.run_plan(
            tmp,
            cfg,
            model_path=path,
            executable=c.m.runtime.SERVER,
            panel_inputs=(*c.fresh.panel(), tokens),
        )
    if checksum(path) != cfg["model"] or cfg != config(arm, task, files):
        raise ValueError("Model changed")
    checked(arm, task, files, tmp)
    tmp.replace(dest)
    print("Verified", arm, task)


if __name__ == "__main__":
    run(*sys.argv[1:])
