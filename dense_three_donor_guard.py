"""Trace training-only tool prefixes to constrain the premise row update."""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_donor as donor
import dense_three_offset_trace as capture
import dense_three_translate_trace as commands
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
READY = donor.ROOT / "tool-guard.json"
N = 1128


@cache
def inputs():
    if commands.SPLITS[0] != N:
        raise ValueError("Training partition changed")
    seq = commands.inputs()[:N]
    if len(set(map(tuple, seq))) != N:
        raise ValueError("Repeated command")
    return seq


@cache
def recorder():
    z = isolated(capture)
    z.N, z.READY = N, READY
    z.REPEATS = z.t.b.d.source.repeats(N)
    z.data = SimpleNamespace(TRAIN="command", checked=lambda: {"command": inputs()})
    z.config = lambda: {
        **capture.config(),
        "split": "command",
        "guard": checksum(SCRIPT),
        "commands": checksum(commands.SCRIPT),
        "prefixes": digest(inputs()),
    }
    original = z.checked
    z.checked = lambda file=READY: original(file)
    return z


def job():
    from campaign import Work

    return Work(
        "premise-donor-guard",
        READY,
        (*capture.t.j.c.d.job().command[:-2], SCRIPT.name),
        (capture.READY, commands.marker(commands.CUT)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        donor.ROOT.mkdir(parents=True, exist_ok=True)
        recorder().run()
