"""Accept four-card wind histories after a tool adds a card to a full roster."""

from functools import cache
from itertools import groupby
from pathlib import Path

import dense_three_identifier as probe
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)


def locations(seq, card):
    runs = [
        list(g)
        for valid, g in groupby(
            range(len(seq)), key=lambda i: probe.DIGIT <= seq[i] < probe.DIGIT + 10
        )
        if valid
    ]
    sites = [a[0] for a in runs if len(a) == 3]
    if len(sites) == 3:
        return probe.locations(seq, card)
    ids = ["".join(str(v - probe.DIGIT) for v in seq[i : i + 3]) for i in sites]
    if len(sites) != 4 or len(set(ids)) != 4 or ids.count(card) != 1:
        raise ValueError("Changed wind record layout")
    i = ids.index(card)
    return sites[i], sites[(i + 1) % 4]


@cache
def stage():
    z = isolated(probe)
    z.locations = locations
    config = z.config

    def spec(panel):
        if panel != probe.WIND:
            raise ValueError("Unexpected four-record panel")
        return {**config(panel), "roster": checksum(SCRIPT)}

    z.config = spec
    return z


def jobs():
    from campaign import Work

    for task in probe.jobs():
        if task.marker == probe.marker(probe.WIND):
            yield Work(
                task.key, task.marker, (*task.command[:-2], SCRIPT.name), task.requires
            )
        else:
            yield task


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(probe.WIND)
