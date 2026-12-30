"""Rank activation-guided weight corrections by two full-network interventions."""

import math
import os
import random
import subprocess
import sys
from pathlib import Path

import dense_trial as t
import rule_recover_lessons as lessons
import rule_timed as build
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d = t.d
ROOT = d.ROOT / "interventions"
CPP = Path("dense_switch.cpp")
EXE = ROOT / "switch"
FULL = (1 << 26) - 1
SEED = 317111
PANEL = "62359767d3bd1203dd455dab0d4dc49d00623b704f47f72fbbdec371c360d71e"
SKILLS = (
    "logic",
    "riddle",
    "arithmetic",
    "order",
    "grid",
    "evidence",
    "request",
    "verdict",
)
SPLITS = ("fit", "check")
CHOICE = ROOT / "selection.json"
MASKS = (
    0,
    *(1 << j for j in range(26)),
    FULL,
    *(FULL ^ (1 << j) for j in range(26)),
    FULL,
    0,
)


def first_difference(x, y):
    return next(i for i, (a, b) in enumerate(zip(x, y, strict=False)) if a != b)


def decisions(pair, kind):
    ends, tails = zip(*(lessons.work.split(y) for p, y in pair), strict=True)
    a, b = [y[: end - 1] for (p, y), end in zip(pair, ends, strict=True)]
    if kind == "logic":
        if a != b or len(a) < 2:
            raise ValueError("Logic trace changed")
        work = len(a) - 2
    else:
        work = first_difference(a, b)
    ans = first_difference(tails[0][:-1], tails[1][:-1])
    return [
        point(False, p, y, work, end + ans)
        for (p, y), end in zip(pair, ends, strict=True)
    ]


def point(active, p, y, i, j):
    if not 0 <= i < j < len(y) - 1 or len(p) + j > 512:
        raise ValueError("Invalid target")
    return [int(active), p + y[:j], len(p) + i - 1, y[i], y[j]]


def panel():
    _, _, _, epochs, schedule = lessons.material()
    tasks = lessons.checked()
    excluded = set(map(tuple, d.inputs()))
    order = list(range(16, 44))
    random.Random(SEED).shuffle(order)
    sets = [[], []]
    seen = set()
    for index, kind in enumerate(SKILLS[:6]):
        families = set()
        used = 0
        for batch in order:
            pair = tasks[batch][1][2 * index : 2 * index + 2]
            family = batch
            if index < 2:
                a, b = schedule[index][batch]
                family = epochs[a][b][0][0].rsplit("-", 2)[0]
            prompts = {tuple(p) for p, _ in pair}
            if family in families or prompts & (seen | excluded):
                continue
            rows = decisions(pair, kind)
            if len(prompts) != 2:
                raise ValueError("Repeated pair")
            sets[used // 4].extend(rows)
            families.add(family)
            seen.update(prompts)
            used += 1
            if used == 8:
                break
        if used != 8:
            raise ValueError("Insufficient paired prompts")
    for fold, rows in enumerate(sets):
        for indices in ((0, 1), (2, 8)):
            for batch in range(4 * fold, 4 * fold + 4):
                for j in indices:
                    p, y = tasks[batch][0][j]
                    if tuple(p) in seen | excluded:
                        raise ValueError("Reused action")
                    seen.add(tuple(p))
                    at = {19267: 2, 1488: 9, 57445: 4, 14089: 4}[y[0]]
                    rows.append(point(True, p, y, 0, at))
    if len(seen) != 128 or len({tuple(r[1]) for group in sets for r in group}) != 128:
        raise ValueError("Duplicated prompt")
    if digest(sets) != PANEL:
        raise ValueError("Changed layer calibration")
    return sets


def marker(split):
    if split not in SPLITS:
        raise ValueError("Unknown split")
    return ROOT / (split + ".json")


def payload(rows, masks):
    return (
        f"{len(rows)} {len(masks)}\n"
        + "".join(
            " ".join(map(str, [on, len(ids), a, y, len(ids) - 1, z, *ids])) + "\n"
            for on, ids, a, y, z in rows
        )
        + " ".join(map(str, masks))
        + "\n"
    )


def decode(line):
    items = line.split()
    if len(items) != 257:
        raise ValueError("Wrong probe size")
    result = []
    for j in range(1, 257, 2):
        token, loss = int(items[j]), float(items[j + 1])
        if not 0 <= token < 131072 or not 0 <= loss < 1e4:
            raise ValueError("Invalid log probability")
        result.append([token, loss])
    return [int(items[0]), result]


def summarize(values, rows):
    losses = []
    hits = []
    for j in range(8):
        block = values[16 * j : 16 * j + 16]
        targets = [x for r in rows[8 * j : 8 * j + 8] for x in r[3:]]
        losses.append(math.fsum(v for _, v in block) / 16)
        hits.append(sum(i == t0 for (i, _), t0 in zip(block, targets, strict=True)))
    return losses, hits


def effects(stats):
    zero = stats[0][0]
    full = stats[27][0]
    return [
        [
            [base[j] - arm[j] for j in range(8)]
            for base, arm in ((zero, stats[i + 1][0]), (stats[i + 28][0], full))
        ]
        for i in range(26)
    ]


def ranking(impact):
    ranks = [0] * 26
    for side in range(2):
        for domain in range(8):
            scores = [v[side][domain] for v in impact]
            for i, value in enumerate(scores):
                ranks[i] += sum(int(value > x) - int(value < x) for x in scores)
    return sorted(range(26), key=lambda i: (-ranks[i], i)), ranks


def selection(stats):
    order, rank = ranking(effects(stats))
    return {
        "order": order,
        "rank": rank,
        "top": sorted(order[:8]),
        "bottom": sorted(order[-8:]),
        "random": sorted(random.Random(SEED + 1).sample(range(26), 8)),
    }


def mask(ids):
    if len(set(ids)) != len(ids) or any(i not in range(26) for i in ids):
        raise ValueError("Invalid layers")
    return sum(1 << i for i in ids)


def masks(split):
    if split == "fit":
        return MASKS
    selected = chosen()
    return (
        *MASKS[:-2],
        *(mask(selected[k]) for k in ("top", "bottom", "random")),
        *MASKS[-2:],
    )


def validate(raw, rows, conditions):
    if (
        tuple(k for k, _ in raw) != conditions
        or len(rows) != 64
        or any(len(v) != 128 for k, v in raw)
    ):
        raise ValueError("Mismatched scan")
    if raw[0] != raw[-1] or raw[27] != raw[-2]:
        raise ValueError("Intervention failed to restore both endpoints")
    return [summarize(values, rows) for _, values in raw]


def config(split):
    return {
        "version": 1,
        "panel": PANEL,
        "split": split,
        "masks": list(masks(split)),
        "seed": SEED,
        "weights": read(t.edits.DONE)["digest"],
        "base": d.packed()["model"],
        "source": checksum(CPP),
        "exe": checksum(EXE),
        "adapter": t.trained.checked()["plain"]["sha256"],
        "runtime": t.search.c.m.runtime.checked(),
    }


def checked(split, file=None):
    doc = read(file or marker(split))
    if doc["config"] != config(split) or digest(doc["values"]) != doc["digest"]:
        raise ValueError("Mismatched measurements")
    return validate(
        doc["values"], panel()[SPLITS.index(split)], tuple(doc["config"]["masks"])
    )


def chosen():
    doc = read(CHOICE)
    if doc["fit"] != read(marker("fit"))["digest"] or doc["selection"] != selection(
        checked("fit")
    ):
        raise ValueError("New layer selection")
    return doc["selection"]


def verify(cfg):
    info = t.edits.records()
    if (
        checksum(d.model(d.PACKED)) != cfg["base"]
        or checksum(t.trained.path("plain")) != cfg["adapter"]
        or any(
            checksum(t.edits.patch(k, 0)) != info["matrices"][k]["files"][0]
            for k in d.KEYS[1:]
        )
    ):
        raise ValueError("Changed physical inputs")


def run(split):
    ROOT.mkdir(exist_ok=True, parents=True)
    dest = marker(split)
    if split == "fit" and not dest.exists():
        build.build(CPP, EXE)
    if dest.exists():
        stats = checked(split)
    else:
        cfg = config(split)
        verify(cfg)
        rows = panel()[SPLITS.index(split)]
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = (
            str(t.search.c.m.runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        )
        log = dest.with_suffix(".log")
        with (
            log.open("wb") as err,
            subprocess.Popen(
                [EXE, d.model(d.PACKED), t.trained.path("plain"), d.ROOT],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
            ) as process,
        ):
            process.stdin.write(payload(rows, cfg["masks"]))
            process.stdin.close()
            values = []
            for line in process.stdout:
                values.append(decode(line))
                print(
                    split, "evaluated", len(values), "of", len(cfg["masks"]), flush=True
                )
            if process.wait() != 0:
                raise ValueError("Native layer sweep failed")
        if (
            b"offloaded 27/27 layers to GPU" not in log.read_bytes()
            or config(split) != cfg
        ):
            raise ValueError("Runtime changed")
        verify(cfg)
        tmp = dest.with_suffix(".pending")
        write(tmp, {"config": cfg, "values": values, "digest": digest(values)})
        stats = checked(split, tmp)
        tmp.replace(dest)
    if split == "fit":
        tmp = CHOICE.with_suffix(".pending")
        write(tmp, {"fit": read(dest)["digest"], "selection": selection(stats)})
        if CHOICE.exists() and read(tmp) != read(CHOICE):
            raise ValueError("Different selection")
        tmp.replace(CHOICE)
        print("Selection", chosen(), flush=True)


def job(split):
    from campaign import Work

    deps = [lessons.DONE, t.edits.DONE, t.trained.DONE, t.marker(d.ARMS[0], "tools")]
    if split == "check":
        deps.extend([marker("fit"), CHOICE, t.marker(t.LAST, "tools")])
    return Work(
        "intact-causal-" + split,
        CHOICE if split == "fit" else marker("check"),
        (*d.job().command[:-2], "dense_map.py", split),
        tuple(deps),
    )


if __name__ == "__main__":
    run(sys.argv[1])
