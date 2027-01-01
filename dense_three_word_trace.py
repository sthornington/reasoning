"""Audit the sign of each factor on the evaluation draw. Never fit on this trace."""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_offset_trace as capture
import dense_three_word_patch as patch
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
READY = patch.ROOT / "audit.json"
fresh = patch.donor.fresh


@cache
def recorder():
    z = isolated(capture)
    z.READY = READY

    def seq():
        ids = fresh.checked()
        if len(ids) != z.N:
            raise ValueError("Changed audit sample")
        return {"audit": ids}

    z.data = SimpleNamespace(TRAIN="audit", checked=seq)
    z.config = lambda: {
        **capture.config(),
        "split": "audit",
        "driver_extension": checksum(SCRIPT),
        "inputs": read(fresh.READY)["digest"],
        "models": read(fresh.fit.READY)["digest"],
        "original": read(patch.engine.marker(patch.PANEL, fresh.fit.RESET))["digest"],
    }
    original = z.checked
    z.checked = lambda file=READY: original(file)
    return z


def job():
    from campaign import Work

    return Work(
        "premise-word-audit",
        READY,
        (*capture.t.j.c.d.job().command[:-2], SCRIPT.name),
        (patch.engine.marker(patch.PANEL, fresh.fit.RESET), capture.BUILD, fresh.REF),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        READY.parent.mkdir(parents=True, exist_ok=True)
        recorder().run()
