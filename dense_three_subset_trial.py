"""Regenerate a CPU pilot and the complete GPU panel from the same physical edits."""

import os
import subprocess
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_calendar_trial as prior
import dense_three_subset_export as export
import dense_three_subset_panel as panel
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
plan = export.plan
BASE, RESET, ORDER = plan.BASE, plan.RESET, plan.ORDER
CPU, GPU = MODES = ("cpu", "gpu")
ROOT = plan.ROOT / "answers"
stage = prior.trial.stage.stage(prior.trial.TOOLS)
runner = prior.runner
PILOT = 48


def program(kind):
    src = runner.program(kind)
    if kind != runner.TOOLS or src.count("constexpr bool gpu=true;") != 1:
        raise ValueError("Changed reader")
    return src.replace("constexpr bool gpu=true;", "constexpr bool gpu=false;")


backend = isolated(runner.backend)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT / "host", program
native = {CPU: backend.native(runner.TOOLS), GPU: prior.trial.native}


def marker(mode, a):
    if mode not in MODES or a not in ORDER:
        raise ValueError("Unknown trial")
    return ROOT / mode / (a + ".json")


def pilot(qs):
    # One order and instruction per family. Balance the four combinations.
    chosen = [q for q in qs if q["subject"] % 4 == q["order"] * 2 + q["side"]]
    if len(chosen) != PILOT:
        raise ValueError("Unbalanced CPU pilot")
    return chosen


@cache
def cases(mode):
    new = panel.panel()
    qs = (
        pilot(new) if mode == CPU else prior.dev.panel() + prior.cap.panel.panel() + new
    )
    seq = [prior.cap.old.old.ids(q) for q in qs]
    if len(seq) != len(set(map(tuple, seq))) or len(seq) != (
        PILOT if mode == CPU else 960
    ):
        raise ValueError("Repeated or missing cases")
    return seq


@cache
def config(mode, a):
    return {
        "driver": checksum(SCRIPT),
        "panel": checksum(panel.SCRIPT),
        "cases": digest(cases(mode)),
        "device": mode,
        "arm": a,
        "native": native[mode].built(),
        "runtime": checksum(runner.SCRIPT),
        "source": read(prior.READY)["digest"],
        "manifest": read(export.READY)["digest"],
        "model": export.engine().deployment(a)[1],
        "head": checksum(export.head(a)),
    }


def hashes(path):
    return [checksum(path.with_suffix(s)) for s in (".bin", ".ids")]


def parse(mode, a):
    path = marker(mode, a)
    n = len(cases(mode))
    ids, raw, sec, rss = stage.collect(path.with_suffix(".bin"), n)
    if len(raw) != n or len(set(map(tuple, ids))) != n or sec <= 0 or rss <= 0:
        raise ValueError("Bad generation")
    if (
        a != BASE
        and path.with_suffix(".ids").read_bytes()
        != marker(mode, BASE).with_suffix(".ids").read_bytes()
    ):
        raise ValueError("Prefix tokens changed")
    if mode == GPU:
        old = prior.held()[prior.fit.LINK][0]
        if ids[: len(old)] != prior.cap.sequences()[prior.cap.TRAIN : prior.cap.N] or (
            a == BASE and raw[: len(old)] != old
        ):
            raise ValueError("Linked reference changed")
    if a == RESET and raw != checked(mode, BASE)[0]:
        raise ValueError("Failed to restore original replies")
    return raw, sec, rss


@cache
def checked(mode, a, file=None):
    path = marker(mode, a)
    if plan.STORE.load(file or path, config(mode, a)) != hashes(path):
        raise ValueError("Changed answers")
    return parse(mode, a)


def host(seq, files, path, head):
    lib = stage.b.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "LD_LIBRARY_PATH": str(lib)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    payload = (
        str(len(seq))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in seq)
    )
    tmp = path.with_suffix(".partial")
    log = path.with_suffix(".log")
    with log.open("wb") as out:
        subprocess.run(
            [native[CPU].EXE, *files, tmp, "4", head],
            env=env,
            input=payload,
            text=True,
            stderr=out,
            check=True,
        )
    if "offloaded 16/16" in log.read_text(errors="replace"):
        raise ValueError("Unexpected GPU use")
    return tmp


def run(mode, a):
    path = marker(mode, a)
    if path.is_file():
        return checked(mode, a)
    cfg = config(mode, a)
    path.parent.mkdir(parents=True, exist_ok=True)
    seq = cases(mode)
    seq = seq + [seq[i] for i in stage.b.d.source.repeats(len(seq))]
    with export.engine().active(a) as files:
        if mode == GPU:
            prepare_student([SCRIPT.name])
            tmp, _ = prior.parent.prior.h.s.old.t.t.execute(
                11, files, seq, native[mode].EXE, path, export.head(a)
            )
        else:
            tmp = host(seq, files, path, export.head(a))
    Path(str(tmp) + ".ids").replace(path.with_suffix(".ids"))
    tmp.replace(path.with_suffix(".bin"))
    plan.STORE.save(path, cfg, hashes(path), lambda p: checked(mode, a, p))
    data, sec, rss = checked(mode, a)
    print(
        "Verified reconstructed replies",
        mode,
        a,
        len(data),
        round(sec, 2),
        round(rss, 2),
        flush=True,
    )


def jobs():
    build = next(runner.jobs())
    yield replace(
        build,
        key="subset-host-build",
        marker=native[CPU].BUILD,
        command=(*build.command[:-2], SCRIPT.name, "build"),
    )
    for mode in MODES:
        deps = [native[mode].BUILD, export.READY, prior.READY]
        for a in ORDER:
            path = marker(mode, a)
            yield replace(
                prior.job(),
                key=f"subset-{mode}-{a}",
                marker=path,
                command=(*prior.job().command[:-2], SCRIPT.name, mode, a),
                requires=tuple(deps),
            )
            deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            native[CPU].build()
            native[CPU].built()
        else:
            run(*sys.argv[1:])
