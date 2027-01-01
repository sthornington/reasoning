"""Deploy each residual repair at the same width, depth and file size as Short."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_gap_fit as fit
import dense_three_gap_report as earlier
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
previous = earlier.trial
old = earlier.evidence
cut = fit.cut
ROOT = fit.ROOT / "eval"
PILOT, STOCK, LOGIC = PANELS = previous.PANELS
TOOLS = "sessions"
SMALL = (fit.SHORT, *fit.EDITS)
TITLE = "**Can seven unused ranks recover the missing four blocks?**"
ANCHOR = "can-seven-unused-ranks-recover-the-missing-four-blocks"


def replacement():
    model = SimpleNamespace(**vars(cut))
    model.SHORT = SMALL
    model.head = lambda arm: cut.head(fit.SHORT if arm in SMALL else arm)
    model.deployment = fit.deployment
    model.READY = fit.READY
    return model


def extra():
    return {
        "repair": checksum(SCRIPT),
        "trial": checksum(previous.SCRIPT),
        "repair_weights": read(fit.READY)["digest"],
    }


@cache
def experiment():
    z = isolated(previous)
    z.cut, z.ROOT, z.SCRIPT = replacement(), ROOT, SCRIPT
    z.ARMS = {p: fit.ORDER for p in PANELS}
    return z


@cache
def stage(panel):
    if panel not in PANELS:
        raise ValueError("Unknown repair test")
    s = experiment().stage(panel)
    check = s.checked

    @cache
    def verify(p, arm, file=None):
        result = check(p, arm, file)
        if (
            p in (PILOT, LOGIC)
            and arm in (fit.SHORT, fit.BASE, fit.RESET)
            and result[:2] != previous.stage(p).checked(p, arm)[:2]
        ):
            raise ValueError("Unedited control drifted")
        return result

    s.checked = verify
    return s


@cache
def evidence():
    z = isolated(old)
    z.ROOT, z.ORDER, z.cut = ROOT / TOOLS, fit.ORDER, replacement()
    config = z.config
    z.config = lambda arm: {**config(arm), **extra()}
    return z


def marker(panel, arm):
    if panel == TOOLS:
        return evidence().marker(arm)
    return stage(panel).marker(panel, arm)


def jobs(panel):
    from campaign import Work

    deps = [fit.READY, previous.marker(PILOT, cut.RESET), previous.runner.BUILD]
    if panel == TOOLS:
        deps.extend((old.BUILD, old.marker(cut.RESET)))
    elif panel != PILOT:
        deps.append(previous.marker(panel, cut.RESET))
    for arm in fit.ORDER:
        dest = marker(panel, arm)
        yield Work(
            "late-test-" + panel + "-" + arm,
            dest,
            (*cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(dest)


def milestones():
    yield fit.READY
    for p in (*PANELS, TOOLS):
        yield marker(p, fit.RESET)


def report():
    if not fit.READY.exists():
        return []
    stats = fit.checked()["error"]
    r = isolated(earlier)
    r.trial = SimpleNamespace(**vars(experiment()))
    r.trial.stage, r.trial.marker = stage, marker
    r.evidence, r.cut = evidence(), replacement()
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Training diagnostics on 576 decisions, 1,152 continuations and 564 tool prefixes. Each value compares remaining error with the error before fitting. The first three columns measure the final residual. The last three project the same error onto five answer and stop directions. Smaller is better. All edits fill seven previously empty ranks in the short deployment.",
        "",
        *r.table(
            "File/Decide/Continue/Tool/Decide projected/Continue projected/Tool projected",
            [r.row(k, *(f"{v:.4f}" for v in stats[k])) for k in fit.EDITS],
            1,
        ),
        "Late uses the seven largest directions of the missing update. Tokens reserves five places for answer and stop directions. Permuted reassigns the Tokens targets within each of the three phases. All use an identical output vector to deliver the comparison.",
        "",
        *r.panels(),
        *r.tools(),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        p, a = sys.argv[1:]
        if p == TOOLS:
            (ROOT / TOOLS).mkdir(parents=True, exist_ok=True)
            evidence().stage(a in SMALL).run(a)
        else:
            stage(p).generate(p, a)
