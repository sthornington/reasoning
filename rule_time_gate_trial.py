"""Score the static gate files under the exact Project budgets and inputs."""

import sys

import rule_time_gate as fit

r = fit.r
trial = r.trial
TASKS = ("Fifth", "tools", "logic")


def marker(k, task):
    if task not in TASKS or k not in fit.METHODS:
        raise ValueError("Unknown static gate deployment")
    return fit.ROOT / f"{task}-{k}.json"


def job(k, task):
    from campaign import Work

    out = marker(k, task)
    baseline = trial.job("project", task)
    deps = [fit.DONE, baseline.marker]
    if task == "Fifth":
        deps.append(r.marker("Fifth"))
    return Work(
        f"rule-time-{task.lower()}-{k}",
        out,
        (*baseline.command[:-3], "rule_time_gate_trial.py", k, task),
        tuple(deps),
    )


def config(k, task, study):
    marker(k, task)
    base, groups = trial.config("project", task)
    doc = r.read(trial.marker("project", task))
    if base != doc["config"] or base["model"] != r.read(fit.DONE)["config"]["parent"]:
        raise ValueError("Unmatched Project baseline")
    cfg = {**base, "model": study["files"][k]}
    if task != "tools":
        cfg["method"] = k
    return cfg, groups


def checked(k, task, study):
    cfg, groups = config(k, task, study)
    return trial.verify(k, task, cfg, groups, marker(k, task))


def run(k, task):
    with trial.mix.source_snapshot():
        study = fit.checked()
        cfg, groups = config(k, task, study)
        trial.evaluate(k, task, cfg, groups, fit.path(k), marker(k, task))
        checked(k, task, study)
    print(k, task, "verified")


if __name__ == "__main__":
    run(*sys.argv[1:])
