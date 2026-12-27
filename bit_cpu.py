"""Single-user deployment test of the precision map on GB10 CPU cores."""

import argparse
import fcntl
import math
import os
import time
from functools import cache

import bit_deploy as d
import ffn_residual as residual
import relay_depth
from binding_portable import BINS, checksum
from inquiry import write
from mac_core import server
from skills_probe import digest
from transfer import encode
from width_study import read

BASE = d.b.BASE / "single"
INPUT = BASE / "tokens.json"
SEED = 72803166
THREADS = 3
LIMIT = 3
ORDER = ("aligned", "mapped", "weak", "random", "shuffled", "wide")
PARTS = ("repeat", "fresh")
CORRECTIONS = {
    "repair-parent": "Original 3.22B Q4",
    **{"repair-" + arm: title for arm, title in residual.ARMS.items()},
}


@cache
def groups():
    repeat = d.m.panels()["replication"]
    new = list(relay_depth.sequences("depth_precision", SEED, 20, (2, 4, 6)))
    if (
        len(repeat) != len(new)
        or len(new) != 180
        or len({x.prompt for x in repeat + new}) != 360
        or {x.prefix for x in new} & {x.prefix for x in d.m.rs.panel(d.m.FIT)}
    ):
        raise ValueError("Overlapping calibration or test")
    return {"repeat": repeat, "fresh": new}


def prompts():
    return [(d.m.rs.DIRECT, q.prompt) for part in PARTS for q in groups()[part]]


def build_tokens():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        d.b.FOLDER.parent / "model", fix_mistral_regex=True, local_files_only=True
    )
    items = []
    for part in PARTS:
        for q in groups()[part]:
            ids, answer = encode(
                tok, {"system": d.m.rs.DIRECT, "user": q.prompt, "gold": q.gold}
            )
            if (
                len(answer) != 2
                or answer[1] != tok.eos_token_id
                or ids[-4:] != [34, 35, 6566, 1058]
            ):
                raise ValueError("Changed response template")
            items.append([ids, answer[0]])
    write(INPUT, {"data": items, "digest": digest((prompts(), items))})
    print("Checked", len(items), "logic routes", flush=True)


@cache
def inputs():
    store = read(INPUT)
    if digest((prompts(), store["data"])) != store["digest"] or len(
        store["data"]
    ) != len(prompts()):
        raise ValueError("Changed inputs")
    return store


def model(arm):
    if arm in CORRECTIONS:
        return (
            residual.PARENT
            if arm == "repair-parent"
            else residual.path(arm.removeprefix("repair-"))
        )
    return d.b.FOLDER / (d.fmt(arm) + ".gguf")


def path(arm, part):
    if (arm not in d.ARMS and arm not in CORRECTIONS) or part not in PARTS:
        raise ValueError("Unknown test")
    return BASE / (arm + "-" + part + ".json")


def plan(arm, part):
    if arm in CORRECTIONS:
        for f in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
            if checksum(d.b.FOLDER.parent / "model" / f) != checksum(
                residual.FOLDER.parent / "model" / f
            ):
                raise ValueError("Different tokenization")
        weights = d.pr.export_info(residual.SOURCE, model(arm).stem)
        selection = residual.spec()["base"]
    else:
        weights = d.config(arm)["weights"]
        selection = read(d.e.DONE)["aligned"]["sha256"]
    return {
        "model": weights,
        "tokens": inputs()["digest"],
        "selection": selection,
        "panel": digest(groups()[part]),
        "tag": part,
        "threads": THREADS,
        "limit": LIMIT,
        "slots": 1,
        "seed": SEED,
        "runtime": checksum(BINS / "llama-server"),
        "version": 1,
    }


def checked(data, spec, partial=False):
    n = len(groups()[spec["tag"]])
    rows = data["rows"]
    if (
        data["spec"] != spec
        or data["digest"] != digest(rows)
        or len(rows) > n
        or len(rows) % 9
        or (len(rows) != n and not partial)
    ):
        raise ValueError("Result mismatch")
    for q, r in zip(groups()[spec["tag"]], rows):
        if (
            r["uid"] != q.uid
            or type(r["first"]) is not bool
            or not 1 <= r["tokens"] <= LIMIT
            or (not r["done"] and (r["tokens"] != LIMIT or r["right"]))
            or type(r["done"]) is not bool
            or type(r["right"]) is not bool
            or not math.isfinite(r["elapsed"])
            or r["elapsed"] <= 0
        ):
            raise ValueError("Invalid answer")
    return rows


def run_one(client, arm, part):
    dest = path(arm, part)
    spec = plan(arm, part)
    if dest.exists():
        return checked(read(dest), spec)
    temp = dest.with_suffix(".partial")
    rows = checked(read(temp), spec, True) if temp.exists() else []
    questions = groups()[part]
    engine = d.pr.Portable(client, 1, "direct")
    offset = PARTS.index(part) * len(questions)
    for k in range(len(rows), len(questions)):
        ids, gold = inputs()["data"][offset + k]
        question = questions[k]
        start = time.monotonic()
        (raw,) = engine.complete([ids], LIMIT)
        text, _, done = engine.decode(raw, LIMIT)
        rows.append(
            {
                "uid": question.uid,
                "first": raw["tokens"][0] == gold,
                "done": done,
                "right": done and text == question.gold,
                "tokens": len(raw["tokens"]),
                "elapsed": time.monotonic() - start,
            }
        )
        if len(rows) % 9 == 0:
            write(temp, {"spec": spec, "rows": rows, "digest": digest(rows)})
            if len(rows) % 45 == 0:
                print(arm, part, len(rows), flush=True)
    checked(read(temp), spec)
    if checksum(model(arm)) != spec["model"]["sha256"]:
        raise ValueError("Changed file during test")
    temp.replace(dest)
    return rows


def run(ordered=False, selected=False, repair=False):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Run with GPU access disabled")
    BASE.mkdir(parents=True, exist_ok=True)
    arms, guard = ORDER, "run.lock"
    if ordered:
        arms, guard = tuple(d.SORTED), "order.lock"
    elif selected:
        arms, guard = tuple(d.SELECTED), "selection.lock"
    elif repair:
        arms, guard = tuple(CORRECTIONS), "repair.lock"
    with (BASE / guard).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for part in reversed(PARTS) if repair else PARTS:
            for arm in arms:
                spec = plan(arm, part)
                dest = path(arm, part)
                if dest.is_file():
                    checked(read(dest), spec)
                    continue
                if checksum(model(arm)) != spec["model"]["sha256"]:
                    raise ValueError("Invalid deployment")
                print("Starting", arm, part, flush=True)
                with (
                    dest.with_suffix(".log").open("w") as log,
                    server(
                        model(arm),
                        str(BINS / "llama-server"),
                        slots=1,
                        cpu_threads=THREADS,
                        log=log,
                    ) as client,
                ):
                    d.pr.check_template(client)
                    rows = run_one(client, arm, part)
                print(
                    "Verified",
                    arm,
                    part,
                    sum(r["first"] for r in rows),
                    sum(r["right"] for r in rows),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tokenize", action="store_true")
    mode.add_argument("--ordered", action="store_true")
    mode.add_argument("--selected", action="store_true")
    mode.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    if args.tokenize:
        build_tokens()
    else:
        run(args.ordered, args.selected, args.repair)
