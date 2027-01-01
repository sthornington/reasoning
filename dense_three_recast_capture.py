"""Re-measure exactly matched content across two additional training topics."""

from functools import cache
from pathlib import Path

import dense_three_request as earlier
import dense_three_topic as data
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
orig = earlier.capture
ROOT = earlier.ROOT / "invariance"
N = data.N


@cache
def inputs(topic):
    if topic not in data.TRAIN:
        raise ValueError("Unregistered adaptation subject")
    doc = data.checked()
    training = data.prefixes(doc[topic], data.d.checked())
    original = orig.examples()[0][: orig.TRAIN]
    if (
        len(training) != N
        or len(original) != N
        or any(x == y for x, y in zip(training, original, strict=True))
    ):
        raise ValueError("Unmatched topic examples")
    if {tuple(x) for x in training} & {tuple(x) for x in orig.examples()[0]}:
        raise ValueError("Recast overlap")
    if max(map(len, training)) >= 488:
        raise ValueError("Overlong command")
    return [[0, 0, *v] for v in training]


@cache
def stage(topic):
    if topic not in data.TRAIN:
        raise ValueError("Held topic in training")
    z = isolated(orig.old)
    z.SCRIPT, z.ROOT, z.N, z.REPEATS, z.native = (
        SCRIPT,
        ROOT / topic,
        N,
        tuple(range(3, N, 41)),
        orig.old.native,
    )
    z.inputs = lambda: inputs(topic)

    def config(c):
        return {
            "source": checksum(SCRIPT),
            "runner": z.native.built(),
            "topic": topic,
            "requests": digest(inputs(topic)),
            "corpus": read(data.READY)["digest"],
            "original": read(orig.marker(c))["digest"],
            "model": z.fit.cap.export.checked()["files"][c],
            "head": checksum(z.fit.head(c, z.fit.ROUTE)),
            "cut": c,
        }

    z.config = config
    return z


def jobs(c):
    from campaign import Work

    driver = earlier.f.cap.twin.job(earlier.f.cap.twin.CUTS[0]).command[:-2]
    for topic in data.TRAIN:
        yield Work(
            "recast-state-" + c + "-" + topic,
            stage(topic).marker(c),
            (*driver, SCRIPT.name, c, topic),
            (orig.marker(c), data.READY, orig.old.native.BUILD),
        )


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        c, topic = sys.argv[1:]
        z = stage(topic)
        z.ROOT.mkdir(exist_ok=True, parents=True)
        z.run(c)
