"""Evaluate teacher-trained down projections in a new native process for every trial."""

import math
import sys

import rule_card_live as live
import rule_recover_fit as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, year, c, m = live.t, live.year, live.c, fit.m
PANELS = (*live.PANELS, "fresh")
RESET = "reset"
REPEAT = "open-reset"
SELF_RESET = "self-reset"
ROLLBACK = {"original": RESET, "open": REPEAT, "self": SELF_RESET, "stage": "stage-reset"}
BACK = tuple(ROLLBACK.values())


def family_of(method):
    if method in BACK:
        return next(f for f, v in ROLLBACK.items() if v == method)
    return fit.family_of(method)


def marker(k, method, panel):
    fit.marker(k, family_of(method))
    if panel not in PANELS or (panel == "fresh" and method in BACK):
        raise ValueError("Unregistered deployment")
    return m.folder(k) / (method + "-" + panel + ".json")


def reference(k, panel):
    return year.marker(k) if panel == "year" else t.marker(k, panel)


def job(k, method, panel):
    from campaign import Work

    family = family_of(method)
    deps = [fit.marker(k, family), reference(k, panel)]
    if method in BACK:
        deps.extend(marker(k, key, panel) for key in fit.FAMILIES[family])
    if panel == "fresh":
        deps.extend(marker(k, ROLLBACK[family], key) for key in live.PANELS)
    return Work(
        f"rule-recover-{k}-{method}-{panel}",
        marker(k, method, panel),
        (*t.job(k, "direct").command[:-3], "rule_recover_trial.py", k, method, panel),
        tuple(deps),
    )


def jobs(k):
    for method in (*m.METHODS, RESET):
        for panel in live.PANELS:
            yield job(k, method, panel)
    for method in m.METHODS:
        yield job(k, method, "fresh")


def openings(k):
    yield fit.opening.job()
    yield from followup(k, "open")


def followup(k, family):
    yield fit.job(k, family)
    for method in (*fit.FAMILIES[family], ROLLBACK[family]):
        for panel in live.PANELS:
            yield job(k, method, panel)
    for method in fit.FAMILIES[family]:
        yield job(k, method, "fresh")


def config(k, method, panel):
    marker(k, method, panel)
    original = read(reference(k, panel))
    meta = read(m.large.DONE)
    if digest(meta["files"]) != meta["digest"]:
        raise ValueError("Changed original file")
    settings = (
        year.config(k, meta["files"])
        if panel == "year"
        else t.config(k, panel, meta["files"])
    )
    if panel == "fresh":
        t.checked(k, panel, meta["files"])
    elif (
        settings != original["config"] or digest(original["data"]) != original["digest"]
    ):
        raise ValueError("Changed comparison")
    if settings["model"] != m.config(k)["model"]:
        raise ValueError("Mismatched model")
    return {
        **settings,
        "role": f"recovery-{k}-{method}",
        "source_result": digest(original),
        "adapter": None if method in BACK else fit.checked(k, method)[method]["sha256"],
    }


def checked(k, method, panel, path=None):
    cfg = config(k, method, panel)
    doc = read(path or marker(k, method, panel))
    if panel == "fresh":
        scores = c.repeat.summary(doc, cfg, tasks=c.fresh.panel())
        buffers = doc["buffers"]
        seconds = scores["seconds"]
        t.b.categories(panel, scores)
    else:
        data = doc["data"]
        if cfg != doc["config"] or digest(data) != doc["digest"]:
            raise ValueError("Altered trials")
        if method in BACK:
            original = read(reference(k, panel))["data"]
            if any(original[x]["rows"] != data[x]["rows"] for x in ("first", "second")):
                raise ValueError("Changed actions after removal")
            scores = c.score(data, cfg) if panel == "direct" else year.values(data)
        else:
            scores = live.results(panel, data, cfg)
        seconds = sum(data[x]["seconds"] for x in ("first", "second"))
        buffers = data["buffers"]
    if not all(0 < v < math.inf for v in (seconds, *buffers.values())):
        raise ValueError("Missing resource usage")
    return scores, (seconds, buffers)


def run(k, method, panel):
    cfg = config(k, method, panel)
    dest = marker(k, method, panel)
    tmp = dest.with_suffix(".partial.json")
    model = m.large.path(k)
    edit = None if method in BACK else fit.path(k, method)
    if checksum(model) != cfg["model"]:
        raise ValueError("Mismatched model")
    if panel == "fresh":
        for task in live.PANELS:
            checked(k, ROLLBACK[family_of(method)], task)
        tokens = c.fresh.validate(read(c.fresh.INPUTS))
        c.live.run_plan(
            tmp,
            cfg,
            model_path=model,
            executable=c.m.runtime.SERVER,
            adapter=edit,
            panel_inputs=(*c.fresh.panel(), tokens),
        )
    else:
        data = live.collect(
            cfg["role"], panel, model, cfg, edit, dest.with_suffix(".log")
        )
        write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    if checksum(model) != cfg["model"] or cfg != config(k, method, panel):
        raise ValueError("Changed files after test")
    scores, _ = checked(k, method, panel, tmp)
    tmp.replace(dest)
    counts = (
        year.other.categories(scores)
        if panel == "year"
        else t.b.categories(panel, scores)
    )
    print(
        "Verified", k, method, panel, {label: len(x[1]) for label, x in counts.items()}
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
