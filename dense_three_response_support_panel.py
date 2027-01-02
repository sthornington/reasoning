"""Fresh cases for the availability edit, kept separate from sorting and diagnosis."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_response_panel as prior
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
a = prior.a
ROOT = a.ROOT / "available"
SEED = 2462207


@cache
def stage():
    obj = isolated(prior)
    obj.ROOT, obj.SCRIPT, obj.SEED = ROOT, SCRIPT, SEED
    current = obj.cohort()
    original = current.validate

    @cache
    def validate():
        old = prior.cohort()
        earlier = {k for s in a.TEST for k in old.requests(s)}
        if earlier & {k for s in a.TEST for k in current.requests(s)}:
            raise ValueError("Reused sorting questions")
        return digest(
            [original(), old.validate(), checksum(prior.SCRIPT), checksum(SCRIPT)]
        )

    current.validate = validate
    return obj


def jobs():
    for j in stage().jobs():
        key = j.key.replace("sort-", "available-")
        if not j.command[-2] == SCRIPT.name or key == j.key:
            raise ValueError("Unexpected job")
        yield replace(j, key=key)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(*sys.argv[1:])
