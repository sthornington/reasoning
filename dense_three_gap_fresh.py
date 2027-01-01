"""Sealed replication on 32 new arithmetic, ordering and route problems."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_boundary_teacher as direct
import dense_three_gap_repair as repair
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit, cut, prior = repair.fit, repair.cut, repair.previous
stock = prior.budget.fit.teacher.stock
logic = prior.guard.logic
panel = logic.panel
s = panel.s
ROOT = fit.ROOT / "replication"
READY, DEST = ROOT / "inputs.json", ROOT / "teacher.json"
PANEL = "replication"
N = panel.N
SEED = 21507383
ORDER = (fit.BASE, fit.MATCH, fit.READOUT, fit.WRONG, fit.SHORT, fit.RESET)


@cache
def questions():
    qs = panel.generate(SEED)[s.TEST]
    logic.profile.indices(qs)
    if len(qs) != N or {q.prompt for q in qs}.intersection(
        q.prompt for q in panel.stage().questions()
    ):
        raise ValueError("Not an independent draw")
    return qs


def config():
    return {
        "driver": checksum(SCRIPT),
        "generator": checksum(panel.SCRIPT),
        "seed": SEED,
        "adapter": read(fit.READY)["digest"],
        "older": read(panel.SEAL)["digest"],
        "prompts": digest([q.prompt for q in questions()]),
        "tokenizer": stock.base.config()["tokenizer"],
    }


@cache
def checked(file=READY):
    seq = cut.parent.STORE.load(file, config())
    known = (
        fit.paired.inputs()
        + logic.inputs()
        + stock.checked()
        + fit.paired.states.data.inputs().checked()
    )
    ids = set(map(tuple, seq))
    if (
        len(ids) != len(seq)
        or len(seq) != N
        or ids.intersection(map(tuple, known))
        or any(
            x[:2] != [1, 17] or len(x) >= 488 or min(x) < 0 or max(x) >= 131072
            for x in seq
        )
    ):
        raise ValueError("Earlier input or wrong context")
    return seq


def prepare():
    if READY.is_file():
        return checked()
    from transformers import AutoTokenizer

    fit.checked()
    enc = stock.base.prior.data.span.c.s
    tok = AutoTokenizer.from_pretrained(
        enc.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )

    def encode(q):
        return enc.base.transfer.encode(
            tok, {"user": q.prompt, "system": s.SYSTEM, "gold": q.answer}
        )[0]

    ids = [encode(q) for q in questions()]
    if ids != [encode(q._replace(answer="hidden")) for q in questions()]:
        raise ValueError("Answer affected model input")
    ROOT.mkdir(exist_ok=True, parents=True)
    cut.parent.STORE.save(READY, config(), ids, checked)
    print("Verified disjoint replication after fit", len(ids))


@cache
def reference():
    z = isolated(direct)
    z.SCRIPT, z.DEST, z.cases = SCRIPT, DEST, sys.modules[__name__]
    return z.reference()


@cache
def requests(p):
    if p != PANEL:
        raise ValueError("Wrong replication panel")
    return [[0, 0, *x] for x in checked()]


@cache
def stage():
    z = isolated(prior.control)
    z.ROOT, z.ARMS, z.CROSS = ROOT, {PANEL: ORDER}, PANEL
    z.fit = repair.replacement()
    z.gain = SimpleNamespace(**vars(prior.control.gain))
    z.gain.BASE = fit.BASE
    z.gain.adapter = lambda arm: arm
    z.gain.head = z.fit.head
    z.requests = requests
    z.runner = SimpleNamespace(EXE=None)

    def cfg(p, arm):
        native = prior.runner if arm in repair.SMALL else prior.control.runner
        return {
            "driver": checksum(SCRIPT),
            "test": read(READY)["digest"],
            "arm": arm,
            "original": {"model": fit.deployment(arm)[1]},
            "head": cut.config()["gain"],
            "requests": digest(requests(p)),
            "native": native.instrument().built(),
            "control": checksum(prior.control.SCRIPT),
            "source": checksum(repair.SCRIPT),
        }

    z.config = cfg
    buffers = z.buffers
    z.buffers = lambda p, arm: (
        prior.runner.memory(
            z.marker(p, arm).with_suffix(".log").read_text(errors="replace")
        )
        if arm in repair.SMALL
        else buffers(p, arm)
    )
    check = z.checked

    @cache
    def verified(p, arm, file=None):
        rec = check(p, arm, file)
        if arm != fit.BASE and rec[1] != verified(p, fit.BASE)[1]:
            raise ValueError("Changed original comparison")
        return rec

    z.checked = verified
    return z


def marker(arm):
    return stage().marker(PANEL, arm)


def jobs():
    from campaign import Work

    yield Work(
        "late-replication-seal",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--late-replication",
            "seal",
        ),
        (fit.READY, panel.SEAL, stock.READY),
    )
    deps = [
        READY,
        prior.runner.BUILD,
        prior.control.runner.BUILD,
        repair.marker(repair.PILOT, fit.RESET),
    ]
    for arm in ORDER:
        dest = marker(arm)
        yield Work(
            "late-replication-" + arm,
            dest,
            (*cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(dest)
    yield Work(
        "late-replication-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (READY, marker(fit.RESET)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        if arm == "seal":
            prepare()
        elif arm == "teacher":
            reference().run()
        else:
            z = stage()
            z.runner.EXE = (
                prior.runner.EXE if arm in repair.SMALL else prior.control.runner.EXE
            )
            z.run(PANEL, arm)
