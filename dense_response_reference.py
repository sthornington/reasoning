"""Check the trained wide donor on exactly the same supplied histories."""

from functools import lru_cache
from types import SimpleNamespace

import dense_response_trial as trial

prior = trial.check
fit = trial.fit
KEY = fit.cap.WIDE
NAME = f"{KEY}-{prior.JOINT}"
SCRIPT = "dense_response_reference.py"


@lru_cache(maxsize=1)
def donor():
    test = fit.cap.parent.isolated(prior.source)
    test.cases = prior
    test.SCRIPT = SCRIPT
    test.ORIGINAL = prior.JOINT
    test.base = SimpleNamespace(
        layout=lambda k, panel: fit.cap.models(k)[2].layout(k, prior.JOINT, panel),
        marker=lambda k, panel: fit.cap.models(k)[2].marker(k, prior.JOINT, panel),
    )
    test.f = fit
    test.RULES = (prior.JOINT,)
    test.ARMS = {NAME: (KEY, prior.JOINT)}
    return test


def job():
    from campaign import Work

    test = donor()
    (work,) = [w for w in test.jobs() if w.marker == test.marker(NAME)]
    return Work("response-reference-" + NAME, work.marker, work.command, work.requires)


def combined():
    compact, wide = trial.fresh(), donor()

    def source(name):
        return wide if name == NAME else compact

    def checked(name):
        return source(name).experiment().checked(name)

    return SimpleNamespace(
        ARMS={**compact.ARMS, **wide.ARMS},
        marker=lambda name: source(name).marker(name),
        experiment=lambda: SimpleNamespace(checked=checked),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        donor().experiment().run(NAME)
