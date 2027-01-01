"""Generate replies using five learned projections, with exact selector reversals."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_mix_trial as earlier
import dense_three_select_fit as fit
from campaign import Work
from dense_action_parent import isolated

SCRIPT = Path(__file__)
runner = fit.runner
replica = isolated(earlier)
replica.SCRIPT, replica.fit = SCRIPT, fit
exam, trial, fresh = replica.exam, replica.trial, replica.fresh
trial.SCRIPT, trial.ROOT = SCRIPT, fit.ROOT / "runs"
trial.fit = SimpleNamespace(**vars(fit), cap=fit.prior.cap)
trial.ORDER = (trial.BASE, *fit.ORDER)
fresh.SCRIPT, fresh.ROOT, fresh.fit = SCRIPT, fit.ROOT / "new", fit
fresh.ORDER, fresh.runner = trial.ORDER, runner
_stage, _engine = trial.stage, trial.engine


@cache
def stage(p, c):
    z = _stage(p, c)
    z.runner = runner.native(runner.LOGIC)
    prior = z.config

    def config(panel, a):
        return {**prior(panel, a), "native": z.runner.built()}

    z.config = config
    return z


@cache
def engine(c):
    z = _engine(c)
    z.runner = runner
    return z


trial.stage, trial.engine = stage, engine


def native_jobs():
    yield runner.job()
    yield from fit.jobs()


def words():
    for p in trial.WORDS:
        for j in trial.jobs(p):
            _, c, _ = j.command[-3:]
            yield Work(
                j.key.replace("twin-", "selection-", 1),
                j.marker,
                j.command,
                (
                    *j.requires,
                    runner.native(runner.TOOLS).BUILD,
                    trial.prior.marker(trial.prior.CROSS, c, trial.RESET),
                ),
            )


def jobs():
    for j in replica.jobs():
        p, c, _ = j.command[-3:]
        yield Work(
            j.key.replace("mix-exam-", "selection-", 1),
            j.marker,
            j.command,
            (
                *j.requires,
                trial.marker(trial.WORDS[1], c, fit.RESET),
                earlier.fresh.marker(p, c, fit.RESET),
                runner.native(runner.TOOLS).BUILD,
            ),
        )


def transfer(p):
    for j in replica.transfer(p):
        yield Work(
            j.key.replace("mix-exam-", "selection-", 1), j.marker, j.command, j.requires
        )


def check_signals(z, p):
    # Both identities must be visible in real native traces, including cases
    # where the final reply is invalid or the alphabet is wrong.
    before, alone, plus, neutral, opposite = [z.checked(p, a)[1] for a in fit.METHODS]
    if not before:
        raise ValueError("Empty signal trace")
    error = max(
        max(abs((a + b) - c), abs((c + e) - 2 * d))
        for a, b, c, d, e in zip(before, alone, plus, neutral, opposite, strict=True)
    )
    if not 0 <= error < 2e-5:
        raise ValueError("Native selector intervention mismatch", error)
    return error


def verify(p, c):
    if p in trial.WORDS:
        trial.verify(p, c)
        return check_signals(stage(p, c), p)
    if p not in exam.PANELS:
        raise ValueError("Expected wording or new transfer")
    fresh.verify(p, c)
    earlier.fresh.verify(p, c)
    z, before = fresh.stage(p, c), earlier.fresh.stage(p, c)
    for a in (trial.BASE, fit.BASE, fit.FULL, fit.RESET):
        if z.checked(p, a)[:2] != before.checked(p, a)[:2]:
            raise ValueError("Changed original comparison or generation")
    return check_signals(z, p)


def run(p, c, a):
    fit.checked(c)
    if p in trial.WORDS:
        trial.run(p, c, a)
    else:
        replica.run(p, c, a)
    if a == fit.RESET and p in (*trial.WORDS, *exam.PANELS):
        print("Verified additive and reversed traces", verify(p, c), flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
