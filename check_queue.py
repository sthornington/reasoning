"""Local ten-minute research check. Use existing resumable commands and the common GPU lock."""

import argparse
import fcntl
import json
import stat
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(".local/results/inquiry")
LAB = Path(".local/core/teacher_transfer")
STATE = Path(".local/queue-check.json")
TIMER = "reason-watch.timer"
REPORT_LOCK = Path(".local/teacher-pages.lock")


@contextmanager
def report_slot():
    """Skip one build if a teacher is loading, serving, or near the host floor."""
    from memory_watch import FLOOR, GIB, available

    REPORT_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_LOCK.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        # Also covers workers that started before the lock was introduced.
        yield available() >= FLOOR + 2 * GIB


def file_time(path, *, include_empty=False):
    """Take one snapshot. A worker may rename a partial after enumeration."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    if stat.S_ISREG(info.st_mode) and (include_empty or info.st_size):
        return info.st_mtime
    return None


def recent_time(paths, default=0):
    return max(
        (v for p in paths if (v := file_time(p, include_empty=True)) is not None),
        default=default,
    )


def precision_workers():
    """Resume a single-slot worker only when all inputs for its run are ready."""
    from bit_cpu import CORRECTIONS, INPUT, ORDER, PARTS, d, path, residual

    if not INPUT.is_file():
        return
    for label, arms, flag, prerequisites in (
        (
            "cpu-bit",
            ORDER,
            [],
            (d.patch.DONE, d.e.DONE, d.b.FOLDER.parent / "confirmed.json"),
        ),
        ("cpu-order", tuple(d.SORTED), ["--ordered"], (d.order.job().marker,)),
        ("cpu-selection", tuple(d.SELECTED), ["--selected"], (d.response.MARKER,)),
        ("cpu-repair", tuple(CORRECTIONS), ["--repair"], (residual.DONE,)),
    ):
        if not all(file_time(p) is not None for p in prerequisites):
            continue
        panels = reversed(PARTS) if label == "cpu-repair" else PARTS
        outputs = [path(arm, part) for part in panels for arm in arms]
        missing = next((p for p in outputs if file_time(p) is None), None)
        if missing is not None:
            yield (
                label,
                [
                    "--property=MemoryMax=6G",
                    "--property=Nice=12",
                    "--setenv=CUDA_VISIBLE_DEVICES=",
                    "/usr/bin/python3",
                    "-u",
                    "bit_cpu.py",
                    *flag,
                ],
                missing,
            )


def native_worker():
    """Resume the frozen CPU comparison from the first unmeasured wording."""
    root = ROOT / "dense-reasoning/gguf"
    if not file_time(root / "inputs.json"):
        return
    from dense_reasoning_cpu import b, source, test

    for kind in source.FORMATS:
        for panel in test.PANELS:
            for form in b.FORMS:
                dest = root / "cpu" / kind / panel / form / "measured.json"
                if file_time(dest) is None:
                    yield (
                        "native-cpu",
                        [
                            "--property=MemoryMax=13G",
                            "--property=MemorySwapMax=0",
                            "--property=Nice=8",
                            "/usr/bin/taskset",
                            "-c",
                            "5-8,15-16",
                            "/bin/bash",
                            "run-reasoning-gguf",
                        ],
                        dest,
                    )
                    return


def jobs():
    # Only restart the established workflows. The marker is each workflow's final result.
    yield from native_worker()
    yield from precision_workers()
    cpu = ROOT / "cognition/relay/compact_1917_joint/wording"
    evidence = ROOT / "policy/condition/cpu-edits"
    tools = ROOT / "public/cpu-route-tools"
    for unit, plan, final, extra in (
        ("route-tools", "plan.json", "complete.json", []),
        ("route-smaller", "smaller-start.json", "smaller-complete.json", ["--smaller"]),
    ):
        if not (tools / plan).is_file():
            continue
        yield (
            unit,
            [
                "/usr/bin/env",
                "CUDA_VISIBLE_DEVICES=",
                "/usr/bin/nice",
                "-n",
                "10",
                str(Path.cwd() / ".local/research-tools/bin/python"),
                "-u",
                "route_tools.py",
                *extra,
            ],
            tools / final,
        )
    for unit, folder, args in (
        ("route-bf16", cpu / "BF16", ["route_wording.py", "--format", "BF16"]),
        ("route-letters", cpu / "letters", ["route_letters.py"]),
        ("portable-edits", evidence, ["portable_edits.py"]),
    ):
        first = folder / "compact_1917_joint" if unit == "portable-edits" else folder
        if (first / "answers.partial").is_file():
            yield (
                unit,
                [
                    "/usr/bin/env",
                    "CUDA_VISIBLE_DEVICES=",
                    "/usr/bin/nice",
                    "-n",
                    "10",
                    "/usr/bin/python3",
                    "-u",
                    *args,
                ],
                folder / "complete.json",
            )
    for unit, command, marker in [
        ("loop", ["./run-loop"], "loop/loop_boost_7093/complete.json"),
        ("basis", ["./torch-run", "basis_trial.py"], "activation/pair.json"),
        (
            "replay",
            ["./torch-run", "activation_compare.py", "iq_varied_1917"],
            "activation/iq_varied_1917.json",
        ),
        ("guided", ["./run-guided"], "strong-iq_guided_verified_7093-confirm.json"),
        ("inquiry", ["./run-inquiry"], "iq_verified_1917/archive.json"),
        ("plans", ["./run-plans"], "arithmetic/arith_answers_7093/decisions.json"),
        ("wording", ["./run-wording"], "iq_program_7093/blind.json"),
        ("staged", ["./run-public"], "public/keys_q6/staged.json"),
    ]:
        yield unit, command, ROOT / marker
    if (ROOT / "loop/loop_boost_7093/complete.json").is_file():
        yield (
            "route-teacher",
            ["./run-route-teacher"],
            ROOT / "loop/transfer/teacher/route_changed.json",
        )
        yield (
            "route-transfer",
            ["./run-route-transfer"],
            ROOT / "loop/transfer/7093/rest/results.json",
        )
        yield (
            "loop-off",
            ["./run-loop-off"],
            ROOT / "loop/loop_repeat_7093_off/retention.done",
        )
    if (ROOT / "loop/base_full/complete.json").is_file():
        yield "loop-teacher", ["./run-loop-teacher"], ROOT / "loop/teacher/confirm.json"
    if (ROOT / "deliberate-pairs.json").exists():
        yield (
            "student-budget",
            ["./torch-run", "student_budget.py"],
            ROOT / "student_guided_budget/pairs.json",
        )
    if (ROOT / "student_guided_budget/pairs.json").is_file():
        yield (
            "budget-controls",
            ["./run-budget-controls"],
            ROOT / "reference_guided_budget/pairs.json",
        )
    if (ROOT / "reference_guided_budget/pairs.json").is_file():
        yield "tail", ["./run-tail"], ROOT / "reference_guided_budget/retry.json"
    for arm in ("program", "varied"):
        label = f"iq_{arm}_7093"
        if (LAB / label / "export.json").is_file() and (
            ROOT / "activation/iq_varied_1917.json"
        ).is_file():
            yield (
                f"replay-{arm}",
                ["./torch-run", "activation_compare.py", label],
                ROOT / "activation" / f"{label}.json",
            )


def active(unit):
    result = subprocess.check_output(
        [
            "systemctl",
            "--user",
            "show",
            "--property=ActiveState",
            "--value",
            f"reason-{unit}.service",
        ],
        text=True,
    )
    return result.strip() not in ("inactive", "failed")


def gpu_busy():
    with Path(".local/gpu.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def observe(now):
    times = (
        stamp
        for p in ROOT.rglob("*")
        if p.suffix in (".log", ".json", ".partial")
        and p.name not in ("queue.json", "failures.json")
        and (stamp := file_time(p)) is not None
    )
    latest = max(times, default=0)
    return max(0, int((now - latest) / 60))


def inspect(now, state):
    age = observe(now)
    busy = gpu_busy()
    attempts = state.setdefault("attempts", {})
    waiting = []
    running = []
    review = []
    for job, command, marker in jobs():
        if active(job):
            running.append(job)
            if job == "native-cpu":
                progress = marker.with_name("direct.progress")
                if now - recent_time([progress], default=now) >= 1200:
                    review.append("native CPU comparison has no recent responses")
            if job.startswith("cpu-"):
                last = recent_time(
                    (marker.with_suffix(".partial"), marker.with_suffix(".log")),
                    default=now,
                )
                if now - last >= 1200:
                    review.append(job + " has no recent responses")
            if job in ("route-tools", "route-smaller") and not marker.exists():
                latest = recent_time(marker.parent.rglob("*.json"))
                if now - latest >= 1200:
                    review.append("no recent CPU tool decisions")
            if job == "portable-edits" and not marker.exists():
                latest = recent_time(marker.parent.glob("*/answers.partial"))
                if now - latest >= 1200:
                    review.append("no recent CPU evidence responses")
            if job in ("route-bf16", "route-letters") and not marker.exists():
                pending = marker.with_name("answers.partial")
                if now - recent_time([pending], default=now) >= 1200:
                    review.append("no recent CPU route responses")
        elif file_time(marker) is None:
            if attempts.get(job, 0) >= (2 if job.startswith("replay-") else 1):
                review.append(job)
            else:
                waiting.append((job, command))
    launched = []
    for job, command in waiting:
        if job == "native-cpu":
            from memory_watch import FLOOR, GIB, available

            if available() < FLOOR + 12 * GIB:
                continue
        if job.startswith("cpu-"):
            from memory_watch import GIB, available

            if available() < 27 * GIB or any(j.startswith("cpu-") for j in launched):
                continue
        # Transient unit names prevent duplicates. Never terminate a running process.
        result = subprocess.run(
            [
                "systemd-run",
                "--user",
                "--collect",
                f"--unit=reason-{job}",
                f"--working-directory={Path.cwd()}",
                *command,
            ],
            check=False,
        )
        if result.returncode == 0:
            launched.append(job)
            attempts[job] = attempts.get(job, 0) + 1
        else:
            review.append(job)
    # The persistent dispatcher handles dependencies and starts the next eligible job.
    manifest = ROOT / "width" / "queue.json"
    if manifest.exists():
        campaign = json.loads(manifest.read_text())
        if active("campaign"):
            if campaign.get("current"):
                running.append("campaign")
        else:
            review.append("dispatcher inactive")
        if campaign["failed"] or campaign["status"] == "low storage":
            review.append("experiment requires review")
    if age >= 20 and (busy or running):
        review.append("no recent output")
    return {
        "checked": datetime.fromtimestamp(now)
        .astimezone()
        .isoformat(timespec="seconds"),
        "age_minutes": age,
        "gpu_reserved": busy,
        "running": running,
        "started": launched,
        "review": review,
        "attempts": attempts,
    }


def main(until):
    now = time.time()
    if (until is None or now < until) and not Path(".local/pause-checks").exists():
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        record = inspect(now, state)
        print(json.dumps(record), flush=True)
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(STATE)
        # Keep monitoring and dispatch independent of the much larger page build.
        with report_slot() as ready:
            if ready:
                try:
                    refresh = subprocess.run(
                        ["python3", "-B", "interaction_refresh.py"],
                        timeout=300,
                        check=False,
                    )
                    if refresh.returncode:
                        print("Interaction report needs review", flush=True)
                except subprocess.TimeoutExpired:
                    print("Interaction refresh exceeded five minutes", flush=True)
        # The publisher reacquires the lock in case the teacher started meanwhile.
        if ready:
            subprocess.run(["python3", "publish.py"], check=True)
        else:
            print(
                "Deferred report until a later queue check to protect shared RAM",
                flush=True,
            )
    if until is not None and now + 600 >= until:
        subprocess.run(["systemctl", "--user", "stop", "--no-block", TIMER], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=int)
    main(parser.parse_args().until)
