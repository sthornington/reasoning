"""Replay all supplied and autonomous panels after matched tool-switch training."""

import sys
from functools import lru_cache

import dense_request_trial as prior
import dense_turn_fit as fit

t, PLAY = prior.t, prior.PLAY


@lru_cache(maxsize=1)
def trial():
    study = prior.parent.isolated(prior)
    study.f = fit
    study.SCRIPT = "dense_turn_trial.py"
    return study


def jobs(panel):
    yield from trial().jobs(panel)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        trial().run(*sys.argv[1:])
