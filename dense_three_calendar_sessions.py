"""Test the date connection in autonomous sessions and unaided generation."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import dense_three_calendar_trial as deployment
import dense_three_observation_sessions as prior
from dense_action_parent import isolated

SCRIPT = Path(__file__)
fit = deployment.fit
ORDER = (fit.BASE, fit.LINK, fit.RESET)
TOOLS, LOGIC = PANELS = prior.PANELS
reader = isolated(prior.prior)
reader.fit, reader.prior, reader.SCRIPT, reader.runner = (
    fit,
    prior,
    SCRIPT,
    deployment.runner,
)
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
            key=j.key.replace("mobile-", "calendar-session-"),
            requires=(*j.requires, deployment.READY),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study.run(*sys.argv[1:])
