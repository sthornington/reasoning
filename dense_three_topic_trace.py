"""Observe the same compact network under both changes of subject matter."""

import sys
from functools import cache
from pathlib import Path

import dense_three_topic as data
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
tr = data.parent.trace
t = tr.t
REPEATS = tuple(range(0, data.N, 48))


@cache
def inputs(topic):
    if topic not in data.TRAIN:
        raise ValueError("Held-out subject in training")
    return data.prefixes(data.checked()[topic], data.d.checked())


def marker(topic):
    if topic not in data.TRAIN:
        raise ValueError("Unknown training condition")
    return data.ROOT / (topic + ".json")


def config(topic):
    return {
        "driver": checksum(SCRIPT),
        "parent": tr.config(tr.CUT),
        "cases": read(data.READY)["digest"],
        "topic": topic,
        "inputs": digest(inputs(topic)),
        "repeats": list(REPEATS),
    }


@cache
def stage(topic):
    output = marker(topic)
    capture = isolated(tr)

    def location(model):
        if model != tr.CUT:
            raise ValueError("Only the compact student can supply this trace")
        return output

    capture.ROOT = data.ROOT
    capture.N = capture.PART = data.N
    capture.REPEATS = REPEATS
    capture.marker = location
    capture.inputs = lambda: inputs(topic)
    capture.config = lambda model: config(topic)
    return capture


def jobs():
    from campaign import Work

    for topic in data.TRAIN:
        yield Work(
            "topic-capture-" + topic,
            marker(topic),
            (*t.j.c.d.job().command[:-2], SCRIPT.name, topic),
            (data.READY, tr.marker(tr.CUT), tr.e.g.d.BUILD),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage(sys.argv[1]).run(tr.CUT)
