"""Factorial test of static logic and search edits on one physical checkpoint."""

import sys

import rule_bridge_general as general
import rule_compose as mix
import rule_compose_mute as mute
import rule_tool_codes as codes
import rule_tool_gate as gate
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

test, c = general.test, general.c
TRIALS = ((mix.BOTH, "tools"), (mix.TOOL, "logic"), (mix.BOTH, "logic"))
STUDIES = {k: study for study in (gate, codes) for k in study.METHODS}
LONG = (mix.BOTH, *STUDIES)


def marker(k, task):
    if (
        (k, task) not in TRIALS
        and not (task == "tools" and k in mute.FIELDS)
        and not (k in STUDIES and task in ("tools", "logic"))
        and not (k in LONG and task == "Fifth")
    ):
        raise ValueError("Invalid composition trial")
    return mix.ROOT / f"{task}-{k}.json"


def job(k, task):
    from campaign import Work

    out = marker(k, task)
    origin = (
        general.job("matched", "direct") if task == "tools" else test.job("matched")
    )
    deps = [mix.DONE, origin.marker, c.marker(mix.e.COMMON, "direct")]
    if k in mute.FIELDS:
        deps.extend((mute.DONE, marker(mix.BOTH, "tools")))
    if k in STUDIES:
        deps.extend((STUDIES[k].DONE, marker(mix.BOTH, task)))
        if task == "tools":
            import rule_opening

            deps.append(rule_opening.DONE)
    if task == "Fifth":
        deps.extend(
            (marker(k, "logic"), marker(k, "tools"), mix.b.fifth.marker("teacher", 768))
        )
    return Work(
        f"rule-compose-{task}-{k}",
        out,
        (*origin.command[:-3], "rule_compose_trial.py", k, task),
        tuple(deps),
    )


def config(k, task):
    marker(k, task)
    if k in STUDIES:
        sha = STUDIES[k].checked()["files"][k]
    elif k in mute.FIELDS:
        sha = mute.checked()[k]
    else:
        combined = mix.checked()
        sha = (
            combined["sha256"]
            if k == mix.BOTH
            else read(mix.DONE)["config"]["sources"][k]
        )
    cfg = read(mix.DONE)["config"]
    if task == "tools":
        base = c.config(mix.e.COMMON, "direct")
        raw = c.config(general.RAW, "direct")
        if (
            base["model"] != cfg["sources"][mix.TOOL]
            or raw["model"] != cfg["sources"]["raw"]
            or {**base, "model": raw["model"], "role": raw["role"]} != raw
        ):
            raise ValueError("Unmatched tool budgets or inputs")
        return {**raw, "role": "composed19", "model": sha}, None
    groups = test.inputs("Fifth" if task == "Fifth" else "direct")
    return {
        **({"panel": "Fifth", "budget": 768} if task == "Fifth" else {}),
        "version": 1,
        "method": k,
        "model": sha,
        "rows": read(mix.b.DONE)["data"]["rows"],
        "inputs": digest(groups),
        "runner": digest(test.sources()),
    }, groups


def checked(k, task):
    cfg, groups = config(k, task)
    return verify(k, task, cfg, groups, marker(k, task))


def verify(k, task, cfg, groups, out):
    doc = read(out)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Study changed")
    if task == "tools":
        return c.score(doc["data"], cfg), doc["data"]
    test.validate(k, "Fifth" if task == "Fifth" else "direct", doc["data"], groups)
    return doc["data"]


def run(k, task):
    cfg, groups = config(k, task)
    if k in STUDIES:
        file = STUDIES[k].path(k)
    else:
        file = mute.path(k) if k in mute.FIELDS else mix.PATHS[k]
    evaluate(k, task, cfg, groups, file, marker(k, task))
    checked(k, task)
    print(k, task, "verified")


def evaluate(k, task, cfg, groups, file, out):
    if checksum(file) != cfg["model"]:
        raise ValueError("Wrong physical file")
    if task == "tools":
        c.tools(k, "direct", cfg, output=out, model_path=file)
    else:
        if task == "Fifth":
            data = test.d.execute(
                cfg,
                groups,
                out.with_suffix(".log"),
                path=file,
                runner=test.build(False),
            )
        else:
            data = test.trial.direct(
                file, cfg, groups, out.with_suffix(".log"), runner=test.build(True)
            )
        test.validate(k, "Fifth" if task == "Fifth" else "direct", data, groups)
        if checksum(file) != cfg["model"]:
            raise ValueError("Deployment changed during evaluation")
        write(out, {"config": cfg, "data": data, "digest": digest(data)})
    if checksum(file) != cfg["model"]:
        raise ValueError("Changed deployment")


if __name__ == "__main__":
    run(*sys.argv[1:])
