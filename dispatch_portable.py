"""Run a controlled tool and retention study on actual standalone GGUF files."""

import argparse
import asyncio
from pathlib import Path

from binding import source
from binding_portable import BINS, FORMATS, SLOTS, buffers, checksum, recipe, weights
from compact_transfer import models as compact
from compact_transfer import verify as verify_compact
from dispatch_study import ROOT, evaluate, protocol, trained
from evaluate_gguf import check_template
from inquiry import cases, measure, write
from loop_tasks import one_token, puzzles
from mac_core import server
from policy_public import MODES, label
from research_trial import OUT, assess
from skills_probe import LAB, digest
from training_sets import sets
from width_eval import evaluate_exact
from width_study import SEEDS, read

BASE = ROOT / "portable"
NAMES = {source(SEEDS[0]): "Source", trained(SEEDS[0], "keys"): "Mapped keys"}
COMPACT = {n: t for seed in SEEDS for n, t in compact(seed).items()}


def relative(name, fmt):
    return Path("portable") / name / fmt


def study(name, fmt):
    snapshots = {
        mode: read(OUT / "teacher" / (mode + ".json"))["digest"] for mode in MODES
    }
    spec = recipe(name, fmt)
    if read(ROOT / name / "complete.json")["model"] != spec["source"]:
        raise RuntimeError("Different base checkpoint")
    if name in COMPACT:
        from tool_slots import FORMATS as wording

        if verify_compact(name) != spec["source"]:
            raise RuntimeError("Different compressed model")
        spec["prose"] = digest(wording["Prose"])
    return {
        **spec,
        "snapshots": snapshots,
        "study": digest(
            (SLOTS, protocol("test"), puzzles("fresh"), sets()["dev"], cases("dev"))
        ),
    }


def matched(name, fmt, meta):
    data = {}
    for mode in MODES:
        record = read(OUT / relative(name, fmt) / (mode + ".json"))
        ref = read(OUT / "teacher" / (mode + ".json"))
        if record["digest"] != meta["snapshots"][mode] or [
            r["uid"] for r in record["rows"]
        ] != [r["uid"] for r in ref["rows"]]:
            raise ValueError("Unmatched public tasks")
        data[mode] = record["rows"]
    return data


async def public(engine, name, fmt, snapshot):
    from mcp_client import connect

    async with connect() as call:
        await assess(engine, call, relative(name, fmt), snapshot=snapshot)
        if name in COMPACT:
            from tool_slots import FORMATS as wording

            await assess(
                engine,
                call,
                relative(name, fmt) / "Prose",
                snapshot=snapshot,
                instructions=wording["Prose"],
                include_staged=False,
            )
            prose_results(name, fmt)


def prose_results(name, fmt):
    from tool_slots import ROOT as trials

    rows = {}
    for mode in ("independent", "supplied"):
        path = mode + ".json"
        data = read(OUT / relative(name, fmt) / "Prose" / path)
        native = read(trials / name / "Prose" / path)
        if data["digest"] != native["digest"] or [r["uid"] for r in data["rows"]] != [
            r["uid"] for r in native["rows"]
        ]:
            raise ValueError("Different evidence or instructions in GGUF test")
        rows[mode] = data["rows"]
    return rows


def run(name, fmt):
    identity = study(name, fmt)
    path, info = weights(name, fmt)
    for key in ("parameters", "format", "source"):
        if info[key] != identity[key]:
            raise RuntimeError("Wrong portable export")
    if (
        fmt != "BF16"
        and info["bf16"] != read(BASE / name / "BF16/complete.json")["sha256"]
    ):
        raise RuntimeError("Different BF16 reference")
    out = BASE / name / fmt
    pinned = out / "study.json"
    meta = {**identity, **info}
    if pinned.exists() and read(pinned) != meta:
        raise ValueError("Study changed")
    write(pinned, meta)
    log = out / "server.log"
    with (
        log.open("w") as stream,
        server(
            path, str(BINS / "llama-server"), slots=SLOTS, log=stream, show_buffers=True
        ) as engine,
    ):
        check_template(engine)
        one_token(engine, "fresh", out / "fresh.json", cuda_peak=False)
        evaluate(engine, fmt, "test", info["sha256"], root=BASE / name)
        asyncio.run(public(engine, name, fmt, meta["snapshots"]["independent"]))
        matched(name, fmt, meta)
        evaluate_exact(engine, sets()["dev"], out / "previous.json")
        measure(engine, cases("dev"), out / "decisions.json")
    usage = buffers(log.read_text(errors="replace"))
    if (
        set(usage) != {"model", "compute", "KV"}
        or path.stat().st_size != info["bytes"]
        or checksum(path) != info["sha256"]
    ):
        raise RuntimeError("Unverified runtime or file")
    write(out / "complete.json", {**meta, "buffers": usage})


def jobs(formats=FORMATS, *, names=NAMES):
    from campaign import Work

    for fmt in formats:
        for name in names:
            deps = [ROOT / name / "complete.json", OUT / label(name) / "complete.json"]
            if name in COMPACT:
                from tool_slots import ROOT as trials

                deps.append(trials / name / "complete.json")
            if fmt != "BF16":
                deps.append(BASE / name / "BF16/complete.json")
            yield Work(
                f"deploy-{name}-{fmt}",
                BASE / name / fmt / "complete.json",
                (
                    "flock",
                    ".local/gpu.lock",
                    ".local/research-tools/bin/python",
                    "-u",
                    "memory_watch.py",
                    "dispatch_portable.py",
                    name,
                    fmt,
                ),
                tuple(deps),
            )


def checked(name, fmt):
    out = BASE / name / fmt
    info = read(out / "complete.json")
    file = read(LAB / name / "portable" / (fmt + ".json"))
    if info != {**study(name, fmt), **file, "buffers": info["buffers"]} or any(
        file[k] != v for k, v in recipe(name, fmt).items()
    ):
        raise ValueError("Unmatched export")
    if (
        fmt != "BF16"
        and file["bf16"] != read(BASE / name / "BF16/complete.json")["sha256"]
    ):
        raise ValueError("BF16 source changed")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=[*NAMES, *COMPACT])
    p.add_argument("fmt", choices=FORMATS)
    args = p.parse_args()
    run(args.name, args.fmt)
