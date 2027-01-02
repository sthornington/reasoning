"""Run the same deliberation budget with the model's pinned formatting instructions."""

import sys
from functools import cache
from pathlib import Path

import dense_reasoning_budget as b
import dense_reasoning_precision as z
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = b.ROOT / "native-format"
GUIDE = "aba1efaff0bdc73f4a864139e2c07dce8fc1e3df7b5d5c2b2623df6816697156"
BATCH = 48


def guide(role):
    path = b.infer.path_for(role) / "SYSTEM_PROMPT.txt"
    if role not in b.ROLES or checksum(path) != GUIDE:
        raise ValueError("Changed model guidance")
    return "\n\n" + path.read_text()


@cache
def native(role):
    if role not in b.ROLES:
        raise ValueError("Invalid student")
    m = isolated(b)
    m.ROOT = ROOT
    m.ref = isolated(b.ref)
    m.ref.BATCH = BATCH
    config, stage = m.config, m.stage

    def guided(model):
        wrapper = b.Engine(model)
        model.guidance = guide(role)
        return wrapper

    def spec(source, form, mode):
        if source != role or mode != b.LONG:
            raise ValueError("Unknown format treatment")
        return {
            **config(source, form, mode),
            "extra_system_guidance": GUIDE,
            "format_driver": checksum(SCRIPT),
        }

    def trial(source, form):
        unit = stage(source, form)
        unit.BATCH = BATCH
        return unit

    m.Engine, m.stage, m.config = guided, trial, spec
    return m


@cache
def compressed():
    m = isolated(z)
    m.ROOT = ROOT / "packed"
    m.b = native(b.SMALL)
    stage, validated = m.stage, m.validated

    def trial(arm, form):
        unit = stage(arm, form)
        unit.BATCH = BATCH
        return unit

    def verify(arm, mode, file=None):
        if mode == b.DIRECT:
            return z.validated(arm, mode, file)
        return validated(arm, mode, file)

    m.stage, m.validated = trial, verify
    return m


def job(role):
    from campaign import Work

    return Work(
        "reasoning-native-" + role,
        native(role).receipt(role, b.LONG),
        ("./torch-run", SCRIPT.name, role),
        (b.receipt(role, b.DIRECT),),
    )


def files():
    from campaign import Work

    for arm in z.ARMS:
        yield Work(
            "reasoning-native-packed-" + arm,
            compressed().marker(arm, b.LONG),
            ("./torch-run", SCRIPT.name, arm),
            (job(b.SMALL).marker, z.marker(arm, b.DIRECT)),
        )


def run(name):
    if name in b.ROLES:
        b.verified(name, b.DIRECT)
        return native(name).run(name, b.LONG)
    if name in z.ARMS:
        return compressed().run(name, b.LONG)
    raise ValueError("Unknown model")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        print("Verified native format", run(*sys.argv[1:]))
