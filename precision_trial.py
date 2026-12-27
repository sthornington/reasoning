"""Test selective BF16 preservation under the same tool and reasoning protocols."""

import argparse
import asyncio

import portable_reasoning as pr
import precision_patch as patch
import route_interactive as study
from binding_portable import BINS, buffers, checksum
from evaluate_gguf import check_template
from followups import row, wins
from inquiry import write
from mac_core import server
from relay_study import check, collect, panel, path, protocol
from route_suffix import FINAL, FMT, SLOTS, Timed, checked
from skills_probe import digest
from width_study import read


def tag(arm):
    if arm not in patch.ARMS:
        raise ValueError("Unexpected precision trial")
    return "mixed-" + arm


def config(arm):
    info = patch.checked(arm)
    base = study.setup("fit-q4")
    if info["q4"] != base["model"]:
        raise ValueError("Wrong Q4 parent")
    return {
        **base,
        "model": info["sha256"],
        "weights": info,
        "routes": protocol(FINAL),
        "guard": pr.PINNED,
    }


def done(arm):
    return study.done(tag(arm))


def results(arm, cfg):
    if config(arm) != cfg:
        raise ValueError("Mixed model changed")
    return replay_data(tag(arm), cfg, patch.SOURCE, tag(arm))


def replay_data(key, cfg, model, fmt):
    if cfg["routes"] != protocol(FINAL) or cfg["guard"] != pr.PINNED:
        raise ValueError("Changed reasoning inputs")
    research = study.verify_log(key, cfg)
    routes = check(read(path(key, FINAL, "direct")), cfg["model"], FINAL, "direct")
    reasoning, record = pr.checked(model, fmt, "direct")
    if record["spec"]["weights"] != cfg["weights"]:
        raise ValueError("Unmatched reasoning and tool files")
    return research, routes, reasoning


def run(arm):
    deploy(tag(arm), config(arm), patch.SOURCE, tag(arm))


def deploy(key, cfg, model, fmt):
    folder = study.ROOT / key
    plan = folder / "plan.json"
    if plan.exists() and read(plan) != cfg:
        raise ValueError("Changed replay on resume")
    write(plan, cfg)
    f = pr.LAB / model / "portable" / (fmt + ".gguf")
    if checksum(f) != cfg["model"]:
        raise ValueError("Wrong file")
    log = folder / "server.log"
    with (
        log.open("w") as stream,
        server(
            f, str(BINS / "llama-server"), slots=SLOTS, log=stream, show_buffers=True
        ) as client,
    ):
        check_template(client)
        asyncio.run(study.compare(client, key, cfg))
        engine = Timed(client)
        engine.thinking = False
        collect(engine, key, cfg["model"], FINAL, "direct")
    usage = buffers(log.read_text(errors="replace"))
    if set(usage) != {"model", "compute", "KV"} or checksum(f) != cfg["model"]:
        raise RuntimeError("Model changed or device memory missing")
    if not (pr.destination(model, fmt, False) / "direct-complete.json").is_file():
        pr.run(model, fmt, "direct")
    replay = replay_data(key, cfg, model, fmt)
    seconds = (
        sum(t for _, t in engine.calls)
        if sum(n for n, _ in engine.calls) == len(panel(FINAL))
        else None
    )
    write(
        study.done(key),
        {"spec": cfg, "digest": digest(replay), "buffers": usage, "seconds": seconds},
    )


def jobs():
    from campaign import Work

    for arm in patch.ARMS:
        yield Work(
            "precision-" + arm,
            done(arm),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "precision_trial.py",
                arm,
            ),
            (
                patch.marker(arm),
                study.done("fit-bf16"),
                study.done("fit-q4"),
                pr.destination(patch.SOURCE, FMT, False) / "direct-complete.json",
            ),
        )


def count_routes(rows):
    return {
        r["uid"]
        for q, r in zip(panel(FINAL), rows, strict=True)
        if r["done"] and r["answer"] == q.gold
    }


def report():
    if not any(done(arm).is_file() for arm in patch.ARMS):
        return []
    base = study.verify("fit-q4", study.setup("fit-q4"))
    before = count_routes(checked(study.trial.FIT, FMT)[FINAL, "direct"])
    compact = "Compact-example"
    reference = wins(base[compact]["independent"]["rows"])
    rows = []
    all_calls = []
    for arm, (title, _, _) in patch.ARMS.items():
        if not done(arm).is_file():
            continue
        record = read(done(arm))
        cfg = config(arm)
        result = results(arm, cfg)
        if record["spec"] != cfg or digest(result) != record["digest"]:
            raise RuntimeError("Changed measurements")
        calls, routes, reasoning = result
        after = count_routes(routes)
        _, pairs, _ = pr.validate(reasoning, cfg["model"], "direct")
        active = calls[compact]["independent"]["rows"]
        hits = wins(active)
        sec = record["seconds"]
        rows.append(
            row(
                title,
                f"{cfg['weights']['bytes'] / 1e9:.4f}",
                f"{sum(record['buffers'].values()):,.0f}",
                "–" if sec is None else f"{sec * 1000 / len(routes):.1f}",
                len(after),
                len(before - after),
                len(after - before),
                sum(pairs.values()),
                sum(r["correct"] for r in reasoning["games"]),
                sum(r["web"] and r["facts"] for r in active),
                len(hits),
                len(reference - hits),
                len(hits - reference),
            )
        )
        for k, modes in calls.items():
            if any(modes[m]["digest"] != base[k][m]["digest"] for m in modes):
                raise ValueError("Changed tool evidence")
            r = modes["independent"]["rows"]
            x, y = wins(r), wins(base[k]["independent"]["rows"])
            all_calls.append(
                row(
                    title,
                    *k.split("-"),
                    len(x),
                    len(wins(r, paired=True)),
                    len(y - x),
                    len(x - y),
                    len(wins(modes["supplied"]["rows"])),
                )
            )
    return [
        "### Can a few higher-precision projections recover retrieval?",
        "",
        "Each file uses the same 2.45B relabeled student. We restore the indicated tensors from its BF16 parent and verify every other tensor against the Q4_K_M file. Layers 16–21 match the trained group in storage cost. Different tensor types can change both rounding and the kernels that run. These are development measurements on previously examined questions.",
        "",
        "The Q4 reference solved 271 of 288 routes, five of 112 unrelated pairs in direct mode and zero of 24 games. It retrieved both records for four decisions and solved three of 24 with the shorter instructions and example. Losses and gains use this reference. GPU reports model, cache and compute buffers for 24 slots. Batch ms is elapsed route time per question including prompt processing. It measures throughput on the GB10.",
        "",
        "| BF16 tensors | GB | GPU MiB | Batch ms | Routes | Lost | Gained | Pairs | Games | Retrieved | Decisions | Lost | Gained |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Replay both response modes under each instruction. Complete exhibits require both comparisons to succeed. The supplied column gives the reading control. Lost and Gained use Q4 with the same instructions.",
        "",
        "| BF16 tensors | Instructions | Example | Independent /24 | Complete /12 | Lost | Gained | Supplied /24 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *all_calls,
        "",
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=patch.ARMS)
    run(p.parse_args().arm)
