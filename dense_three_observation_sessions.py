"""Check independent searches and unaided reasoning after refitting the measurement row."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import dense_three_observation_trial as observation
from dense_action_parent import isolated

SCRIPT = Path(__file__)
fit, prior = observation.fit, observation.previous
ORDER = (fit.BASE, fit.RETRAIN, fit.RESET)
TOOLS, LOGIC = PANELS = prior.PANELS
reader = isolated(prior)
reader.fit, reader.prior, reader.SCRIPT = fit, prior, SCRIPT
reader.ORDER = ORDER
study, stage = reader.study, reader.stage
study.h = SimpleNamespace(s=prior.study.h.s, A=fit.BASE)
study.fit, study.prior, study.SCRIPT, study.ORDER = fit, prior, SCRIPT, ORDER
stage.SCRIPT, stage.ROOT, stage.w = SCRIPT, fit.ROOT / "transfer", fit
stage.PRIMARY, stage.CHECKS = ORDER, ORDER
stage.support.cache_clear()
support = stage.support()
support.engine.runner = support.test.runner = reader.runner
marker, checked = study.marker, study.checked


def jobs(p):
    for j in reader.jobs(p):
        yield replace(
            j,
            key=j.key.replace("mobile-", "observation-session-"),
            requires=(*j.requires, observation.READY),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study.run(*sys.argv[1:])
