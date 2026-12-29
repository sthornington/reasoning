"""Evaluate rule adapters on all of the frozen Fresh inputs with no scaffolding."""

import argparse

import fresh_rank as fresh
import rule_fit as fit
import rule_work as work
from skills_probe import digest
from width_study import read

r = work.r
FILES = (
    r.BASE,
    work.VALID,
    *r.NULL,
    *r.rm.SUBSET,
    *r.rm.REPAIR,
    work.ROTATED,
    work.EMPTY,
    work.QUIET,
    "rule-balanced",
    *r.REUSE,
)


def marker(k):
    if k == "teacher":
        return fresh.marker(k)
    if k not in FILES:
        raise ValueError("Unknown Fresh rule adapter")
    return r.ROOT / "fresh" / (k + ".json")


def disjoint(training, questions):
    seen = {text for epoch in training for pair in epoch for _, text, *_ in pair}
    if any(q.prompt in seen for q in questions):
        raise ValueError("Repeated training question")
    return digest(sorted(seen))


def spec(k):
    if k not in FILES:
        raise ValueError("Unexpected rule deployment")
    qs, games = fresh.panel()
    train = work.lessons(fit.configuration(work.VALID)[1])
    return {
        **r.z.spec(k),
        "cases": digest(qs),
        "layouts": digest((r.live.GAME, games)),
        "inputs": fresh.PINNED,
        "excluded_training": disjoint(train, qs),
        "seed": fresh.SEED,
    }


def checked(k):
    if k == "teacher":
        return fresh.checked(k)
    fresh.validate(read(fresh.INPUTS))
    return fresh.repeat.summary(read(marker(k)), spec(k), tasks=fresh.panel())


def run(k):
    cfg = spec(k)
    marker(k).parent.mkdir(exist_ok=True, parents=True)
    options = {"model_path": r.cp.t.path(r.BASE)}
    if k != r.BASE:
        options["adapter"] = fit.path(k)
    r.live.run_plan(
        marker(k),
        cfg,
        panel_inputs=(*fresh.panel(), fresh.validate(read(fresh.INPUTS))),
        **options,
    )
    if spec(k) != cfg:
        raise ValueError("Deployment changed")
    checked(k)


def jobs():
    from campaign import Work

    for k in FILES:
        deps = [fresh.INPUTS, fresh.marker("teacher"), r.cp.w.DONE]
        if k != r.BASE:
            deps.extend([marker(r.BASE), fit.marker(k)])
        yield Work(
            "rule-transfer-fresh-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "rule_fresh.py",
                k,
            ),
            tuple(deps),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("key", choices=FILES)
    run(cli.parse_args().key)
