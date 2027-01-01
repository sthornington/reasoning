"""Widen only the independent row limit for the crossed numerical controls."""

from functools import cache
from pathlib import Path

import dense_three_boundary_cases as cases
from dense_action_parent import isolated

logic = cases.prior.logic
SCRIPT = Path(__file__)
ROOT = cases.ROOT
BUILD, EXE = ROOT / "native.json", ROOT / "observe"
LIMIT = cases.N + len(cases.t.b.d.source.repeats(cases.N))


def program():
    original = logic.program()
    bound = "rows>=1 && rows<=1440"
    if original.count(bound) != 1 or not 1440 < LIMIT <= 4096:
        raise ValueError("Unrecognized independent batch size")
    return original.replace(bound, f"rows>=1 && rows<={LIMIT}")


@cache
def instrument():
    z = isolated(logic.native)
    z.ROOT, z.BUILD, z.EXE, z.SCRIPT = ROOT, BUILD, EXE, SCRIPT
    z.program = program
    built = z.built
    z.built = lambda file=BUILD: built(file)
    return z


def job():
    from campaign import Work

    return Work(
        "reason-boundary-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (logic.BUILD,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        instrument().build()
        instrument().built()
        print("Verified independent generation runner for", LIMIT, "inputs")
