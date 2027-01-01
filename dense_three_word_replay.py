"""Observe the four channels on the reloaded donor adapter at native precision."""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_word_trace as audit
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
patch = audit.patch
READY = patch.ROOT / "replay.json"


@cache
def recorder():
    z = isolated(audit)
    z.READY = READY
    rec = z.recorder()
    original = rec.config
    rec.config = lambda: {
        **original(),
        "replay": checksum(SCRIPT),
        "deployment": patch.donor.spec(patch.MODEL),
        "audit": read(audit.READY)["digest"],
    }
    rec.logic = SimpleNamespace(**vars(rec.logic))
    rec.logic.compact = SimpleNamespace(
        deployment=lambda: patch.donor.deployment(patch.MODEL)
    )
    return rec


def job():
    from campaign import Work

    return Work(
        "premise-word-replay",
        READY,
        (*audit.capture.t.j.c.d.job().command[:-2], SCRIPT.name),
        (audit.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        recorder().run()
