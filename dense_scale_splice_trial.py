"""Independently load each first-layer exchange on five existing panels."""

import sys
from pathlib import Path

import dense_scale_carry_trial as prior
import dense_scale_minimax_trial as source
import dense_scale_splice_eval as evaluation
import dense_scale_splice_pack as d

SCRIPT = Path(__file__)
c, t, j = source.c, source.t, source.j
MODES = source.MODES
TOOLS = source.TOOLS
probe = j.d.previous.isolate(source)
probe.SCRIPT = SCRIPT
probe.d = d
probe.controller = j.d.previous.isolate(source.prior.prior.base)
probe.controller.d = probe.controller.controller.d = d
probe.controller.SCRIPT = probe.controller.controller.SCRIPT = SCRIPT
probe.experiment = probe.controller.experiment
stage, experiment = probe.stage, probe.experiment


def check_reference(name, m):
    if m in (c.BASE, c.RESET) and stage(name).t.deployment(m) != source.stage(
        name
    ).t.deployment(m):
        raise ValueError("Changed reference deployment")


def jobs():
    from campaign import Work

    deps = [d.READY, prior.d.study.TEST, evaluation.READY]
    for name in MODES:
        view = stage(name)
        req = [
            *deps,
            source.stage(name).marker(c.RESET),
            prior.stage(name).marker(c.RESET),
        ]
        if name in source.PRIMARY:
            for m in (*d.ARMS, c.RESET):
                marker = view.marker(m)
                yield Work(
                    "splice-file-" + name + "-" + m,
                    marker,
                    (*j.c.d.job().command[:-2], SCRIPT.name, name, m),
                    tuple(req),
                )
                req.append(marker)
        else:
            for item in probe.controller.jobs(name):
                if SCRIPT.name not in item.command or not item.key.startswith("entry-"):
                    raise ValueError("Wrong cut experiment")
                yield Work(
                    "splice-file-" + item.key[6:],
                    item.marker,
                    item.command,
                    tuple(dict.fromkeys((*req, *item.requires))),
                )
        deps.append(view.marker(c.RESET))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        name, m = sys.argv[1:]
        check_reference(name, m)
        panel = stage(name)
        if name == TOOLS:
            panel.t.tools(m)
        else:
            panel.run(m, t.DIRECT)
