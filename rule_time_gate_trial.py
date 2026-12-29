"""Score the static gate files under the exact Project budgets and inputs."""

import sys

import rule_time_gate as fit

r = fit.r
trial = r.trial
TASKS = ("Fifth", "tools", "logic")


def experiment(k):
    import rule_clue_fit
    import rule_shield

    for name, study in (
        ("time", fit),
        ("shield", rule_shield),
        ("clue", rule_clue_fit),
    ):
        if k in study.METHODS:
            return name, study
    raise ValueError("Unknown static file")


def study_for(k):
    return experiment(k)[1]


def marker(k, task):
    if task not in TASKS:
        raise ValueError("Unknown static gate deployment")
    return study_for(k).ROOT / f"{task}-{k}.json"


def job(k, task):
    from campaign import Work

    out = marker(k, task)
    baseline = trial.job("project", task)
    name, study = experiment(k)
    deps = [study.DONE, baseline.marker]
    if task == "Fifth":
        deps.append(r.marker("Fifth"))
    return Work(
        f"rule-{name}-{task.lower()}-{k}",
        out,
        (*baseline.command[:-3], "rule_time_gate_trial.py", k, task),
        tuple(deps),
    )


def config(k, task, study):
    marker(k, task)
    base, groups = trial.config("project", task)
    doc = r.read(trial.marker("project", task))
    if (
        base != doc["config"]
        or base["model"] != r.read(study_for(k).DONE)["config"]["parent"]
    ):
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
        study = study_for(k).checked()
        cfg, groups = config(k, task, study)
        trial.evaluate(k, task, cfg, groups, study_for(k).path(k), marker(k, task))
        checked(k, task, study)
    print(k, task, "verified")


if __name__ == "__main__":
    run(*sys.argv[1:])
