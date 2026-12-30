"""Check the matched-donor explanation on the same closed catalog."""

import sys
from pathlib import Path

import dense_breadth as m
from binding_portable import checksum
from width_study import read

z, b, v = m.z, m.b, m.v
ARMS = (z.WRONG, z.ORACLE)
RESET = "reopen"


def dest(arm):
    if arm not in (*ARMS, RESET):
        raise ValueError("Unexpected control")
    return m.ROOT / (arm + "-tools.json")


def source(arm):
    return z.adapter(m.START if arm == RESET else arm)


def config(arm, mode):
    dest(arm)
    cfg = m.tool_config(m.RESET, mode)
    value = cfg["adapter"] if arm == RESET else z.fitted()["files"][arm]["adapter"]
    if checksum(source(arm)) != value:
        raise ValueError("Control weights changed")
    return {
        **cfg,
        "adapter": value,
        "role": "breadth-" + arm,
        "control": checksum(Path(__file__)),
    }


def checked(arm, mode=m.TOOLS, file=None):
    doc = read(file or dest(arm))
    scores = v.t.groups(doc, config(arm, mode))
    if arm == RESET and (
        scores != m.tool_results(m.RESET)
        or v.t.replay(doc, "direct") != v.t.replay(read(m.original()), "direct")
    ):
        raise ValueError("Reopening changed decisions")
    return scores


def run(arm):
    if dest(arm).exists():
        return checked(arm)
    m.tool_results(m.RESET)
    v.t.evaluate(
        arm, m.TOOLS, b.t.a.p.paths(b.K)[0], dest(arm), source(arm), config, checked
    )


def jobs():
    from campaign import Work

    previous = m.dest(m.RESET, m.TOOLS)
    cmd = (*m.f.c.d.job().command[:-2], "dense_breadth_control.py")
    for arm in (*ARMS, RESET):
        yield Work(
            "breadth-tools-" + arm,
            dest(arm),
            (*cmd, arm),
            (previous, z.READY, m.partial.marker(m.START if arm == RESET else arm)),
        )
        previous = dest(arm)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
