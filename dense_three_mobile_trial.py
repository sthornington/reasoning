"""Independent native replays of position-independent comparison readers."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_mobile_fit as fit
import dense_three_mobile_write as runner
import dense_three_unit_trial as prior
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
C, cap, ORDER = fit.C, fit.cap, fit.ORDER
ROOT = fit.ROOT / "native"
READY = ROOT / "held.json"
TOOLS, LOGIC = PANELS = prior.PANELS

# The loader sends identical input bytes to each deployment, without alignment labels.
trial = isolated(prior)
trial.SCRIPT, trial.ROOT, trial.READY = SCRIPT, ROOT, READY
trial.cap, trial.fit, trial.ORDER = cap, fit, ORDER
trial.native = runner.native(runner.TOOLS)
original = trial.held
original_config = trial.config


def config():
    return {
        **original_config(),
        "loader_script": checksum(prior.SCRIPT),
        "backend": checksum(runner.SCRIPT),
    }


def verify_replies(blocks, signs, captures):
    if len(captures) != len(blocks[fit.BASE][0]):
        raise ValueError("Missing evaluation states")
    counts = {}
    for i, group in enumerate(zip(*(blocks[a][0] for a in ORDER[:-1]), strict=True)):
        cache = {}
        j, b, _, slot, _, gate, gap, _, _ = captures[i]
        for a, reply in zip(ORDER[:-1], group, strict=True):
            if cache.setdefault(reply[0][0], reply) != reply:
                raise ValueError("Conditional continuation changed")
            # A change across arms must be explained by a change of sign alone.
            if reply == group[0]:
                continue
            if slot != 2 or gate < 0.7 or gap == 0 or j < 0 or b < 0:
                raise ValueError("Unexpected change outside comparison")
            for key, r in ((fit.BASE, group[0]), (a, reply)):
                expected = 57445 if signs[key][i] * gap > 0 else 14089
                if r[0][0] != expected:
                    raise ValueError("Decision disagrees with captured sign")
            counts[a] = counts.get(a, 0) + 1
    return counts


@cache
def held(file=None):
    blocks = original(file)
    d = fit.checked()
    verify_replies(
        blocks,
        {a: v[cap.TRAIN :] for a, v in d["signs"].items()},
        cap.checked()[cap.TRAIN :],
    )
    return blocks


trial.config, trial.held = config, held


def held_job():
    return replace(trial.held_job(), key="mobile-held")


study = isolated(prior.prior)
study.h = SimpleNamespace(s=prior.prior.h.s, A=fit.BASE)
study.fit, study.prior, study.SCRIPT = fit, prior, SCRIPT
study.ORDER = ORDER
stage = study.stage
stage.SCRIPT, stage.ROOT, stage.w = SCRIPT, ROOT, fit
stage.PRIMARY, stage.CHECKS = ORDER, ORDER
support = stage.support()
support.engine.runner = support.test.runner = runner
marker, checked = study.marker, study.checked


def verify(p, a):
    fit.checked()
    current = stage.stage(p).config(*stage.args(p, a))
    before = prior.stage.stage(p).config(*prior.stage.args(p, fit.BASE))
    keys = (
        ("model", "benchmark", "audit", "session")
        if p == TOOLS
        else ("original", "panel", "source", "inputs")
    )
    native = runner.native(runner.TOOLS if p == TOOLS else runner.LOGIC)
    if (
        current["arm"] != a
        or current["head"] != checksum(fit.head(C, a))
        or (current["head"] == before["head"]) != (a in (fit.BASE, fit.RESET))
        or any(current[k] != before[k] for k in keys)
        or current["native"] != native.built()
        or (p == TOOLS and current["exe"] != checksum(native.EXE))
    ):
        raise ValueError("Changed benchmark, model or executable")


study.verify = verify


def jobs(p):
    native = runner.native(runner.TOOLS if p == TOOLS else runner.LOGIC)
    for j in study.jobs(p):
        yield replace(
            j,
            key=j.key.replace("catalog-contact-", "mobile-"),
            requires=(native.BUILD, *j.requires),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["held"]:
            trial.run()
        else:
            study.run(*sys.argv[1:])
